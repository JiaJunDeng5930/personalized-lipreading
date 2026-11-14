"""Official SMIRK geometry with the existing motion-only phoneme recognizer.

SMIRK's neural image generator and visual features are not inference inputs.
The cache contains FLAME expression and jaw motion in canonical head coordinates.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .adaptation import AdaptationConfig, adapt_checkpoint
from .common import MIN_MOTION_FRAMES, choose_device, read_jsonl, save_json, sha256, write_jsonl
from .data import features, fit_statistics, load_motion
from .inference import MotionRecognizer
from .pretrained_transfer import save_checkpoint
from .spectre import MOTION_FPS, sample_video_frames


class SmirkEncoder(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        import timm
        # Complete SMIRK weights replace the ImageNet initializer used in training.
        # Shape and global-pose branches are independent and add no speech inputs.
        self.encoder = timm.create_model('tf_mobilenetv3_large_minimal_100',
                                         pretrained=False, features_only=True)
        self.projection = nn.Linear(self.encoder.feature_info[-1]['num_chs'], 55)
        source = torch.load(checkpoint, map_location='cpu', weights_only=True)
        weights = {}
        for key, value in source.items():
            if key.startswith('smirk_encoder.expression_encoder.'):
                key = key.removeprefix('smirk_encoder.expression_encoder.')
                key = key.replace('expression_layers.0', 'projection')
                weights[key] = value
        self.load_state_dict(weights, strict=True)
        self.eval()

    def forward(self, images):
        expression = self.projection(self.encoder(images)[-1].mean((-1, -2)))
        jaw = torch.cat([torch.relu(expression[:, 52:53]), expression[:, 53:55].clamp(-.2, .2)], -1)
        # Global rotation is explicitly canonical, not an estimated camera pose.
        return dict(expression=expression[:, :50], pose=torch.cat([torch.zeros_like(jaw), jaw], -1),
                    eyelid=expression[:, 50:52].clamp(0, 1))


def crop_face(rgb, landmarks):
    from skimage.transform import estimate_transform, warp
    low, high = landmarks.min(0), landmarks.max(0)
    center = (low + high) / 2
    size = int((high - low).sum() / 2 * 1.4)
    source = np.array([center + [-size/2, -size/2], center + [-size/2, size/2],
                       center + [size/2, -size/2]])
    transform = estimate_transform('similarity', source, np.array([[0, 0], [0, 223], [223, 0]]))
    # The published demo quantizes the warped crop before RGB/255 normalization.
    image = warp(rgb, transform.inverse, output_shape=(224, 224), preserve_range=True).astype(np.uint8)
    return image.transpose(2, 0, 1).astype(np.float32) / 255


def open_face_landmarker(landmarks):
    import mediapipe as mp

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(landmarks)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1,
        min_face_detection_confidence=.1, min_face_presence_confidence=.1)
    return mp, mp.tasks.vision.FaceLandmarker.create_from_options(options)


class SmirkExtractor:
    def __init__(self, checkpoint, landmarks, device='cpu'):
        self.device = torch.device(choose_device(device))
        self.encoder = SmirkEncoder(checkpoint).to(self.device)
        self.identity = dict(extractor='SMIRK', checkpoint_sha256=sha256(checkpoint),
                             landmark_sha256=sha256(landmarks), preprocessing='smirk-official-mp478-scale1.4-v1')
        self.mp, self.detector = open_face_landmarker(landmarks)

    def close(self):
        self.detector.close()

    @torch.inference_mode()
    def extract(self, video, output, batch_size=16):
        # DEFENSE: an external zero batch size prevents bounded extraction from progressing.
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        started = time.perf_counter()
        batches, crops, detection = [], [], []
        previous = None
        source_fps = None
        for index, rgb, source_fps in sample_video_frames(video):
            image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            detected = self.detector.detect(image).face_landmarks
            if detected:
                height, width = rgb.shape[:2]
                landmarks = np.array([(point.x * width, point.y * height) for point in detected[0]])
                previous = crop_face(rgb, landmarks)
                # DEFENSE: damaged initial GRID frames can precede the first observed face.
                if not detection:
                    crops.extend([previous] * index)
                    detection.extend([-2] * index)
            elif previous is None:
                continue
            # DEFENSE: detection can fail on an isolated decoded camera frame;
            # hold the preceding observed image and expose the absent evidence.
            crops.append(previous)
            detection.append(1 if detected else 0)
            while len(crops) >= batch_size:
                batch = torch.from_numpy(np.stack(crops[:batch_size])).to(self.device)
                batches.append(self.encoder(batch))
                del crops[:batch_size]
        # DEFENSE: no observed face cannot define a usable three-dimensional motion track.
        if previous is None or len(detection) < MIN_MOTION_FRAMES:
            raise ValueError('Insufficient observed face frames')
        if crops:
            batch = torch.from_numpy(np.stack(crops)).to(self.device)
            batches.append(self.encoder(batch))
        values = {key: torch.cat([batch[key] for batch in batches]).cpu().numpy() for key in batches[0]}
        metadata = dict(self.identity, video_sha256=sha256(video), source_fps=source_fps,
                        frame_rate=MOTION_FPS, precision='float32',
                        representation='FLAME expression50+jaw3 in canonical head coordinates; no identity or camera estimate')
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, **values, timestamps=np.arange(len(detection)) / MOTION_FPS,
                            detector_status=np.array(detection, np.int8), metadata=json.dumps(metadata, sort_keys=True))
        temporary.replace(output)
        return dict(frames=len(detection), seconds=time.perf_counter()-started,
                    recorded_seconds=len(detection)/MOTION_FPS, missing_frames=sum(value != 1 for value in detection))


def extract_manifest(manifest, checkpoint, landmarks, output, split=None, batch_size=16, device='cpu'):
    rows = read_jsonl(manifest)
    if split:
        rows = [row for row in rows if row['split'] == split]
    # DEFENSE: a misspelled external split must not produce a successful zero-row run.
    if not rows:
        raise ValueError('No selected recordings')
    extractor = SmirkExtractor(checkpoint, landmarks, device)
    output = Path(output)
    extracted, reports = [], []
    started = time.perf_counter()
    try:
        for index, row in enumerate(rows):
            # DEFENSE: donor-frame windows are not standalone recordings and would overrun the reading budget.
            if 'first_frame' in row or 'end_frame' in row:
                raise ValueError('Extract standalone videos, not donor-frame windows')
            path = output / 'motion' / (hashlib.sha256(row['id'].encode()).hexdigest()[:16] + '.npz')
            if path.exists():
                metadata = cache_identity(path)
                # DEFENSE: resumable extraction must not reuse a cache from another video or geometry model.
                if any(metadata[key] != value for key, value in extractor.identity.items()) or metadata['video_sha256'] != sha256(row['video']):
                    raise ValueError(f'Stale SMIRK cache: {row["id"]}')
            else:
                reports.append(dict(id=row['id'], **extractor.extract(row['video'], path, batch_size)))
            extracted_row = dict(row, features=str(path.resolve()))
            if 'features' in row:
                extracted_row['original_features'] = row['features']
            extracted.append(extracted_row)
            write_jsonl(output / 'manifest.jsonl', extracted)
            if (index + 1) % 10 == 0:
                print(json.dumps(dict(extracted=index+1, total=len(rows), seconds=time.perf_counter()-started)), flush=True)
    finally:
        extractor.close()
    save_json(output / 'extraction.json', dict(identity=extractor.identity, device=str(extractor.device), rows=len(rows),
                                              newly_extracted=len(reports), reused_caches=len(rows)-len(reports),
                                              seconds=time.perf_counter()-started, recordings=reports))


def cache_identity(path):
    with np.load(path, allow_pickle=False) as cache:
        return json.loads(str(cache['metadata']))


def initialize(base, manifest, output, ridge=1.0):
    rows = [row for row in read_jsonl(manifest) if row['split'] == 'calibration']
    # DEFENSE: this personal cross-geometry initialization must not mix people or use an empty support set.
    if not rows or len({row['speaker'] for row in rows}) != 1:
        raise ValueError('One nonempty calibration speaker required')
    # DEFENSE: --ridge is the strictly positive regularizer of the paired linear solve.
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError('ridge must be positive')
    state = torch.load(base, map_location='cpu', weights_only=True)
    identity = cache_identity(rows[0]['features'])
    # DEFENSE: an original SPECTRE cache has compatible dimensions but is not a SMIRK observation.
    if identity.get('extractor') != 'SMIRK':
        raise ValueError('Initialization requires SMIRK geometry')
    state['smirk_geometry'] = {key: identity[key] for key in ('extractor', 'checkpoint_sha256', 'landmark_sha256', 'preprocessing')}
    check_motion_identity(state, rows)
    # DEFENSE: two unrelated videos can have identical frame clocks; a paired initializer requires the same recording.
    if any(cache_identity(row['features'])['video_sha256'] != cache_identity(row['original_features'])['video_sha256'] for row in rows):
        raise ValueError('Paired geometry was not extracted from the same video')
    stats = fit_statistics([dict(row, split='train') for row in rows])
    old_stats = {key: value.numpy() if isinstance(value, torch.Tensor) else value for key, value in state['stats'].items()}
    paired = [(load_motion(row['features']), load_motion(row['original_features'])) for row in rows]
    # DEFENSE: paired regressions require the same real video frames on both sides.
    if any(len(x) != len(y) or not np.allclose(tx, ty) for (x, tx), (y, ty) in paired):
        raise ValueError('SMIRK and original geometry clocks differ')
    x = np.concatenate([features(raw, stats) for (raw, _), _ in paired]).astype(np.float64)
    y = np.concatenate([features(raw, old_stats) for _, (raw, _) in paired]).astype(np.float64)
    xm, ym = x.mean(0), y.mean(0)
    matrix = np.linalg.solve((x-xm).T @ (x-xm) + ridge * np.eye(x.shape[1]), (x-xm).T @ (y-ym))
    bias = ym - xm @ matrix
    weight = state['model']['project.0.weight'].numpy().copy()
    state['model']['project.0.weight'] = torch.tensor((weight @ matrix.T).astype(np.float32))
    state['model']['project.0.bias'] += torch.tensor((weight @ bias).astype(np.float32))
    state['stats'] = {key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value for key, value in stats.items()}
    # Source metrics describe the unmodified projection, not this calibrated initializer.
    for key in ('validation', 'validation_ids', 'epoch', 'manifest_sha256', 'initialization_sha256'):
        state.pop(key, None)
    state['train_ids'] = [row['id'] for row in rows]
    state['smirk_initialization'] = dict(base_sha256=sha256(base), manifest_sha256=sha256(manifest),
                                        calibration_ids=[row['id'] for row in rows], ridge=ridge,
                                        source='paired calibration geometry only')
    save_checkpoint(output, state)


def adapt(base, manifest, output, steps=2400, budget_seconds=300.0, batch_size=16):
    state = torch.load(base, map_location='cpu', weights_only=True)
    rows = read_jsonl(manifest)
    calibration = [row for row in rows if row['split'] == 'calibration']
    check_motion_identity(state, calibration)
    # DEFENSE: a regression initializer already used its support, so adaptation may not report a smaller budget.
    if set(state['smirk_initialization']['calibration_ids']) != {row['id'] for row in calibration}:
        raise ValueError('Initialization and adaptation calibration recordings differ')
    state, report = adapt_checkpoint(state, calibration,
        AdaptationConfig(steps=steps, batch_size=batch_size, budget_seconds=budget_seconds, word_aux=True))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    save_checkpoint(output/'adapted.pt', state)
    report.update(checkpoint_sha256=sha256(output/'adapted.pt'), initialization_sha256=sha256(base))
    save_json(output/'adaptation.json', report)


def check_motion_identity(state, rows):
    for row in rows:
        metadata = cache_identity(row['features'])
        # DEFENSE: the two FLAME extractors share array shapes but learn different coefficient mappings.
        if any(metadata.get(key) != value for key, value in state['smirk_geometry'].items()):
            raise ValueError('Motion does not match the SMIRK recognizer geometry')


def predict(checkpoint, manifest, output, split='validation', beam=64, top_n=16):
    recognizer = MotionRecognizer(checkpoint)
    rows = [row for row in read_jsonl(manifest) if row['split'] == split]
    # DEFENSE: a misspelled external split must not produce a successful zero-query run.
    if not rows:
        raise ValueError('No selected queries')
    check_motion_identity(recognizer.state, rows)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    predictions, blind, mapping = [], [], {}
    for row in rows:
        opaque = hashlib.sha256(('smirk-blind:' + row['id']).encode()).hexdigest()[:12]
        payload, arrays, _, phones = recognizer.predict(row['features'], opaque, beam=beam, top_n=top_n)
        payload['pronunciation_profile'] = recognizer.state['profile']
        np.savez_compressed(output/(opaque+'.npz'), **arrays)
        blind.append(payload)
        mapping[opaque] = row['id']
        predictions.append(dict(id=row['id'], opaque_id=opaque, status='ok', phones=phones))
    write_jsonl(output/'predictions.jsonl', predictions)
    write_jsonl(output/'blind_payloads.jsonl', blind)
    save_json(output/'private_id_map.json', mapping)
    save_json(output/'run.json', dict(checkpoint_sha256=sha256(checkpoint), total=len(rows), split=split,
                                      input='SMIRK FLAME expression50+jaw3; no video features or audio'))
