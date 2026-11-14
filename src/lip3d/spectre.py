"""Renderer-free adapter for official SPECTRE weights.

The pretrained ResNet50 and MobileNetV2 predict FLAME coefficients. The
additive DECA residual and five-frame temporal convolution follow upstream.
No FLAME mesh assets or PyTorch3D are needed to export the coefficients.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet50, mobilenet_v2
from .common import MIN_MOTION_FRAMES

MOTION_FPS = 25.0
PREPROCESSING_VERSION = '0.3.0-dlib68-25fps'


def _fuse_spatial_batch_norm(module):
    for child in module.children():
        _fuse_spatial_batch_norm(child)
    previous = None
    # In the two fixed torchvision backbones, adjacent registered Conv2d/BN
    # children are also adjacent in forward. Fold the pretrained running moments
    # once, instead of reading and writing every activation again at inference.
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d) and previous is not None and isinstance(previous[1], nn.Conv2d):
            setattr(module, previous[0], torch.nn.utils.fuse_conv_bn_eval(previous[1], child))
            setattr(module, name, nn.Identity())
        previous = name, child


def flame_from_spectre(base, residual):
    """Compose SPECTRE's residual with the pretrained FLAME base coefficients."""
    pose = base[:, 200:206].clone()
    pose[:, 3:] += residual[:, 50:]
    return dict(expression=base[:, 150:200] + residual[:, :50], pose=pose,
                shape=base[:, :100], camera=base[:, 206:209])

class ShapeEncoder(nn.Module):

    def __init__(self):
        super().__init__()
        self.encoder = resnet50(weights=None)
        self.encoder.fc = nn.Identity()
        self.layers = nn.Sequential(nn.Linear(2048, 1024), nn.ReLU(), nn.Linear(1024, 236))

    def forward(self, x):
        return self.layers(self.encoder(x))

class ExpressionEncoder(nn.Module):

    def __init__(self):
        super().__init__()
        self.encoder = mobilenet_v2(weights=None)
        self.temporal = nn.Sequential(nn.Conv1d(1280, 256, 5, padding=2), nn.BatchNorm1d(256), nn.ReLU())
        self.layers = nn.Sequential(nn.Linear(256, 53))

    def spatial(self, x):
        return self.encoder.features(x).mean((-1, -2))

    def temporal_features(self, x):
        x = torch.cat([x[:1].expand(2, -1), x, x[-1:].expand(2, -1)])
        return self.temporal(x.T.unsqueeze(0)).squeeze(0).T[2:-2]

    def temporal_forward(self, x):
        y = self.layers(self.temporal_features(x))
        jaw = torch.cat([torch.relu(y[:, 50:51]), y[:, 51:53]], -1)
        return torch.cat([y[:, :50], jaw], -1)

class SpectreEncoder(nn.Module):

    def __init__(self, checkpoint, device='cpu', precision='float32', expression_checkpoint=None):
        super().__init__()
        self.E_flame = ShapeEncoder()
        self.E_expression = ExpressionEncoder()
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        state = state.get('state_dict', state)
        if 'E_flame' not in state:
            converted = {'E_flame': {}, 'E_expression': {}}
            for k, v in state.items():
                for part in converted:
                    if part + '.' in k:
                        converted[part][k.split(part + '.', 1)[1]] = v
            state = converted
        self.E_flame.load_state_dict(state['E_flame'], strict=True)
        self.E_expression.load_state_dict(state['E_expression'], strict=True)
        if expression_checkpoint is not None:
            from .common import sha256
            from .joint import apply_expression_adapter
            adaptation = torch.load(expression_checkpoint, map_location='cpu', weights_only=True)
            # DEFENSE: the output-head update belongs to one specific base model.
            if adaptation['spectre_sha256'] != sha256(checkpoint):
                raise ValueError('Expression checkpoint/SPECTRE mismatch')
            apply_expression_adapter(self.E_expression, adaptation)
        self.to(device=device, memory_format=torch.channels_last).eval()
        _fuse_spatial_batch_norm(self.E_flame)
        _fuse_spatial_batch_norm(self.E_expression)
        self.device_name = device
        self.precision = precision

    @torch.inference_mode()
    def forward(self, faces, batch_size=16):
        # DEFENSE: callers can supply tensors directly, without video preprocessing.
        if faces.ndim != 4 or faces.shape[1:] != (3, 224, 224) or (not len(faces)):
            raise ValueError('Expected [T,3,224,224]')
        # DEFENSE: image tensors outside RGB [0,1] invalidate the pretrained encoder.
        if not torch.isfinite(faces).all() or faces.min() < 0 or faces.max() > 1.0001:
            raise ValueError('Expected RGB float images in [0,1]')
        return self._encode_batches(faces.split(batch_size))

    @torch.inference_mode()
    def _encode_batches(self, batches, cache_encoder_features=False):
        base = []
        temporal = []
        for x in batches:
            x = x.to(self.device_name).contiguous(memory_format=torch.channels_last)
            with torch.autocast(torch.device(self.device_name).type, dtype=torch.bfloat16,
                                enabled=self.precision == 'bfloat16'):
                base.append(self.E_flame(x).float())
                temporal.append(self.E_expression.spatial(x).float())
        # Only the small spatial features survive an image batch. The temporal
        # convolution still sees the whole utterance, including batch boundaries.
        base = torch.cat(base)
        spatial = torch.cat(temporal)
        residual = self.E_expression.temporal_forward(spatial)
        result = flame_from_spectre(base, residual)
        if cache_encoder_features:
            result.update(spectre_spatial=spatial, spectre_base=base)
        return result

def crop_face(rgb, landmarks):
    from skimage.transform import estimate_transform, warp
    left, top = landmarks.min(0)
    right, bottom = landmarks.max(0)
    size = (right - left + (bottom - top)) / 2 * 1.6
    center = np.array([(right + left) / 2, (bottom + top) / 2])
    src = np.array([center + [-size / 2, -size / 2], center + [-size / 2, size / 2], center + [size / 2, -size / 2]])
    t = estimate_transform('similarity', src, np.array([[0, 0], [0, 223], [223, 0]]))
    return warp(rgb, t.inverse, output_shape=(224, 224)).astype(np.float32).transpose(2, 0, 1)


def sample_video_frames(video):
    import cv2
    cap = cv2.VideoCapture(str(video))
    # DEFENSE: --video can name a missing file or an unsupported video format.
    if not cap.isOpened():
        raise ValueError(f'Cannot open {video}')
    # KNOWN LIMITATION: variable-frame-rate files need per-frame presentation
    # timestamps; this reader accepts constant-frame-rate camera recordings.
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    try:
        # DEFENSE: a corrupt video header can omit a usable frame rate.
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError('Invalid frame rate')
        source_index = 0
        sample_index = 0
        rgb = None
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            last_bgr = bgr
            target = int(np.floor(sample_index * fps / MOTION_FPS + 0.5))
            if target == source_index:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                while target == source_index:
                    yield sample_index, rgb, fps
                    sample_index += 1
                    target = int(np.floor(sample_index * fps / MOTION_FPS + 0.5))
            source_index += 1
        # The nearest sample can fall just beyond the last source image.
        # Use the actual last image, which may have been skipped earlier.
        if sample_index / MOTION_FPS < source_index / fps - 1e-8:
            rgb = cv2.cvtColor(last_bgr, cv2.COLOR_BGR2RGB)
        while rgb is not None and sample_index / MOTION_FPS < source_index / fps - 1e-8:
            yield sample_index, rgb, fps
            sample_index += 1
    finally:
        cap.release()
    # DEFENSE: a valid container can contain no decodable video frames.
    if source_index == 0:
        raise ValueError('Empty video')

class FaceCropper:

    def __init__(self, predictor_path, detection_stride=10):
        import dlib
        self.dlib = dlib
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(str(predictor_path))
        self.stride = detection_stride

    def detect(self, rgb):
        import cv2
        scale = min(1.0, 240 / rgb.shape[1])
        small = cv2.resize(rgb, None, fx=scale, fy=scale)
        boxes = self.detector(small, 0)
        if boxes:
            b = max(boxes, key=lambda b: b.area())
            return self.dlib.rectangle(round(b.left() / scale), round(b.top() / scale), round(b.right() / scale), round(b.bottom() / scale))
        boxes = self.detector(rgb, 1)
        return max(boxes, key=lambda b: b.area()) if boxes else None

    def _frames(self, video):
        return sample_video_frames(video)

    def batches(self, video, batch_size=16):
        # DEFENSE: --batch-size is an external integer used as the memory bound.
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        rect = None
        faces = []
        indices = []
        statuses = []
        for i, rgb, source_fps in self._frames(video):
            first = rect is None
            if first or i % self.stride == 0:
                b = self.detect(rgb)
                status = int(b is not None)
                if b is not None:
                    rect = b
            else:
                status = -1
            if rect is None:
                continue
            pts = self.predictor(rgb, rect)
            lm = np.array([(p.x, p.y) for p in pts.parts()], np.float32)
            crop = crop_face(rgb, lm)
            # Initial damaged MPEG frames occur in GRID. Keep their time slots,
            # repeat the first observable face, and mark the absent evidence -2.
            for index in range(0 if first else i, i + 1):
                faces.append(crop)
                indices.append(index)
                statuses.append(-2 if index < i else status)
                if len(faces) == batch_size:
                    yield (torch.from_numpy(np.stack(faces)), np.asarray(indices) / MOTION_FPS,
                           np.asarray(statuses, np.int8), source_fps)
                    faces, indices, statuses = [], [], []
        # DEFENSE: a face-free video cannot supply any observed facial movement.
        if rect is None:
            raise ValueError('No face detected anywhere in the video')
        if faces:
            yield (torch.from_numpy(np.stack(faces)), np.asarray(indices) / MOTION_FPS,
                   np.asarray(statuses, np.int8), source_fps)

    def read(self, video):
        batches = list(self.batches(video))
        faces, times, statuses, _ = zip(*batches)
        statuses = np.concatenate(statuses)
        return (torch.cat(faces), np.concatenate(times), statuses,
                int(np.flatnonzero(statuses != -2)[0]))


def extraction_provenance(checkpoint, landmarks, precision='float32', expression_checkpoint=None):
    from .common import sha256
    provenance = dict(extractor='SPECTRE official weights, renderer-free',
                checkpoint_sha256=sha256(checkpoint), landmark_sha256=sha256(landmarks),
                representation='FLAME2020, expression50 and axis-angle pose',
                input_range='RGB[0,1]', precision=precision,
                landmarks='dlib68 instead of upstream ibug', frame_rate=MOTION_FPS,
                spatial_batch_norm_fused=True,
                fps_policy='nearest frame at 25 Hz, preserving constant-frame-rate duration',
                preprocessing_version=PREPROCESSING_VERSION,
                expression_checkpoint_sha256=sha256(expression_checkpoint) if expression_checkpoint else None)
    return provenance

def export_motion(encoder, cropper, video, output, provenance, batch_size=16,
                  cache_encoder_features=False):
    times, statuses = [], []
    source_fps = None

    def images():
        nonlocal source_fps
        for faces, timestamps, status, source_fps in cropper.batches(video, batch_size):
            times.append(timestamps)
            statuses.append(status)
            yield faces

    values = encoder._encode_batches(images(), cache_encoder_features)
    times = np.concatenate(times)
    # DEFENSE: truncated corpus recordings can decode only 1–4 sampled frames;
    # the phoneme recognizer rejects them, so extraction must not publish success.
    if len(times) < MIN_MOTION_FRAMES:
        raise ValueError(f'Video has fewer than {MIN_MOTION_FRAMES} usable motion frames')
    status = np.concatenate(statuses)
    first = int(np.flatnonzero(status != -2)[0])
    from .common import sha256
    metadata = dict(provenance, first_detected_frame=first, video_sha256=sha256(video),
                    preprocessing_version=PREPROCESSING_VERSION, source_fps=source_fps,
                    frame_rate=MOTION_FPS)
    p = Path(output)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **{k: v.cpu().numpy() for k, v in values.items()}, timestamps=times, detector_status=status, metadata=json.dumps(metadata, sort_keys=True))
    tmp.replace(p)
    return dict(frames=len(times), duration_seconds=len(times) / MOTION_FPS,
                first_detected_frame=first, source_fps=source_fps, frame_rate=MOTION_FPS)
