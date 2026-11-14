"""Capture timestamped mouth appearance and SMIRK geometry from the same video."""
from __future__ import annotations

from hashlib import sha256 as hash_bytes
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

import cv2
import numpy as np
import torch

from .common import choose_device, read_jsonl, sha256, write_jsonl
from .smirk_geometry import SmirkEncoder, crop_face, open_face_landmarker


_ANCHORS = (33, 263, 2, 61, 291)
# Five anchors from ViSpeR's canonical mean face, in its 256-pixel coordinates.
_CANONICAL = np.array([
    [92.522456, 94.368760],
    [166.677101, 93.565623],
    [128.870180, 137.302534],
    [107.167606, 157.196068],
    [152.192840, 156.987111],
], dtype=np.float32)
_PATCH_SIZE = 96
_RGB_SIZE = 24
_STEM_SIZE = 512
_STEM_HALO = 2
_GEOMETRY_SIZE = 53
_EXTRACTOR_VERSION = 'duration-native-pts-v1'


def _mouth_crop(rgb, landmarks):
    anchors = landmarks[list(_ANCHORS)].astype(np.float32)
    affine, _ = cv2.estimateAffinePartial2D(anchors, _CANONICAL, method=cv2.LMEDS)
    if affine is None or not np.isfinite(affine).all():
        return None
    center = anchors[-2:].mean(axis=0) @ affine[:, :2].T + affine[:, 2]
    half = _PATCH_SIZE // 2
    center = np.round(np.clip(center, half, 256 - half))
    affine[:, 2] -= center - half
    return cv2.warpAffine(rgb, affine, (_PATCH_SIZE, _PATCH_SIZE))


class _Appearance:
    def __init__(self, stem, device, batch_size, max_gap):
        self.stem = stem
        self.device = device
        self.batch_size = batch_size
        self.max_gap = max_gap
        self.size = _STEM_SIZE if stem is not None else _RGB_SIZE ** 2 * 3
        self.values = {}
        self.pending = []
        self.left = []
        self.previous_time = None

    def add(self, index, timestamp, patch):
        if self.stem is None:
            if patch is not None:
                rgb = cv2.resize(patch, (_RGB_SIZE, _RGB_SIZE), interpolation=cv2.INTER_AREA)
                self.values[index] = rgb.reshape(-1).astype(np.float32) / 255.
            return

        if patch is None or (self.previous_time is not None
                             and timestamp - self.previous_time > self.max_gap):
            self.finish_run()
        if patch is not None:
            self.pending.append((index, patch))
            self.previous_time = timestamp
            if len(self.pending) == self.batch_size + _STEM_HALO:
                self._encode(self.batch_size)

    def _encode(self, count):
        from torchvision.transforms.functional import rgb_to_grayscale

        pending = self.pending
        start = len(self.left)
        images = np.stack(self.left + [patch for _, patch in pending])
        video = torch.from_numpy(images[:, 4:92, 4:92]).permute(0, 3, 1, 2)
        video = (rgb_to_grayscale(video.float() / 255.) - .421) / .165
        encoded = self.stem(video[None].to(self.device))
        if encoded.shape != (1, len(images), _STEM_SIZE):
            raise ValueError('Expected a ViSpeR stem with one 512-element feature per frame')
        selected = encoded[0, start:start + count].float().cpu().numpy()
        if not np.isfinite(selected).all():
            raise ValueError('Nonfinite appearance stem output')
        self.values.update((pending[i][0], value) for i, value in enumerate(selected))
        self.left = (self.left + [patch for _, patch in pending[:count]])[-_STEM_HALO:]
        self.pending = pending[count:]

    def finish_run(self):
        if self.pending:
            self._encode(len(self.pending))
        self.left.clear()
        self.previous_time = None


def _geometry_features(encoder, device, crops):
    encoded = encoder(torch.from_numpy(np.stack(crops)).to(device))
    features = torch.cat((encoded['expression'], encoded['pose'][:, 3:6]), dim=-1)
    return features.float().cpu().numpy()


def _pack(observations, count, size):
    values = np.zeros((count, size), dtype=np.float32)
    available = np.zeros(count, dtype=bool)
    if observations:
        indices = list(observations)
        values[indices] = np.stack(list(observations.values()))
        available[indices] = np.isfinite(values[indices]).all(axis=-1)
        values[~available] = 0.
    return values, available


@torch.inference_mode()
def _extract(row, device, mp, detector, geometry_encoder, stem, batch_size):
    cap = cv2.VideoCapture(str(row['video']), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open video {row["video"]}')
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f'Video has no usable rate for its terminal frame {row["video"]}')
        declared_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        # Only local consecutive frames contribute to the stem. The absolute
        # cap also limits temporal support on low-rate or variable-rate input.
        appearance = _Appearance(stem, device, batch_size, min(1.5 / fps, .08))
        geometry = {}
        geometry_indices, geometry_crops = [], []
        timestamps = []
        seen = set()
        decoded = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            decoded += 1
            timestamp = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.
            if not np.isfinite(timestamp):
                raise ValueError(f'Video has nonfinite presentation timestamps {row["video"]}')
            if timestamp in seen:
                continue
            if timestamps and timestamp < timestamps[-1]:
                raise ValueError(f'Video decoder returned out-of-order timestamps {row["video"]}')
            seen.add(timestamp)
            index = len(timestamps)
            timestamps.append(timestamp)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            faces = detector.detect(image).face_landmarks
            patch = None
            if faces:
                height, width = rgb.shape[:2]
                landmarks = np.array([(point.x * width, point.y * height) for point in faces[0]])
                if np.isfinite(landmarks).all() and (np.ptp(landmarks, axis=0) > 1.).all():
                    patch = _mouth_crop(rgb, landmarks)
                    if geometry_encoder is not None:
                        geometry_indices.append(index)
                        geometry_crops.append(crop_face(rgb, landmarks))
            appearance.add(index, timestamp, patch)
            if len(geometry_crops) == batch_size:
                geometry.update(zip(geometry_indices, _geometry_features(
                    geometry_encoder, device, geometry_crops)))
                geometry_indices.clear()
                geometry_crops.clear()
    finally:
        cap.release()

    if not timestamps or (decoded > 1 and len(timestamps) == 1):
        raise ValueError(f'No usable presentation timeline for {row["video"]}')
    appearance.finish_run()
    if geometry_crops:
        geometry.update(zip(geometry_indices, _geometry_features(
            geometry_encoder, device, geometry_crops)))
    rgb, rgb_valid = _pack(appearance.values, len(timestamps), appearance.size)
    motion, motion_valid = _pack(geometry, len(timestamps), _GEOMETRY_SIZE)
    # The video backend exposes actual frame PTS but does not expose the
    # terminal frame's duration. Prefer the supplied media duration and
    # estimate the last frame's end from its PTS and the reported period.
    start = min(0., timestamps[0])
    duration = row.get('duration_seconds')
    if duration is None:
        duration = declared_frames / fps
    duration = float(duration)
    if not np.isfinite(duration) or duration <= 0:
        duration = 0.
    end = start + duration
    if end <= timestamps[-1]:
        end = timestamps[-1] + 1. / fps
    return dict(timestamps=np.asarray(timestamps, dtype=np.float64), start=start, end=end,
                appearance=rgb, appearance_valid=rgb_valid,
                geometry=motion, geometry_valid=motion_valid)


def capture_manifest(manifest, output, landmarks, geometry_checkpoint=None, device='cpu',
                     stem=None, batch_size=32):
    """Write same-source observation caches and report complete input coverage."""
    started = monotonic()
    rows = read_jsonl(manifest)
    if batch_size < 1 or not rows or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Expected a positive batch size and unique, nonempty recording manifest')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(choose_device(device))
    frontend = torch.jit.load(str(stem), map_location=device).eval() if stem is not None else None
    geometry_sha = sha256(geometry_checkpoint) if geometry_checkpoint is not None else None
    identity = dict(version=_EXTRACTOR_VERSION, geometry=geometry_sha,
                    landmarks=sha256(landmarks), stem=sha256(stem) if stem is not None else None)
    geometry_encoder = SmirkEncoder(geometry_checkpoint).to(device) if geometry_checkpoint is not None else None
    mp, detector = open_face_landmarker(landmarks)
    captured = []
    try:
        for row in rows:
            record = dict(row)
            record.pop('observations', None)
            try:
                digest = sha256(row['video'])
                if 'video_sha256' in row and row['video_sha256'] != digest:
                    raise ValueError(f'Video digest differs from the manifest for {row["id"]}')
                metadata = json.dumps(dict(identity, video_sha256=digest,
                                           duration_seconds=row.get('duration_seconds')), sort_keys=True)
                name = hash_bytes((row['id'] + '\0' + metadata).encode()).hexdigest()
                path = output / f'{name}.npz'
                if not path.is_file():
                    values = _extract(row, device, mp, detector, geometry_encoder, frontend, batch_size)
                    with NamedTemporaryFile(dir=output, suffix='.npz', delete=False) as temporary:
                        partial = Path(temporary.name)
                        try:
                            np.savez_compressed(temporary, **values, metadata=metadata)
                            temporary.close()
                            partial.replace(path)
                        finally:
                            partial.unlink(missing_ok=True)
                record.pop('error', None)
                record.update(status='ok', observations=str(path.resolve()))
            except (KeyError, OSError, ValueError, RuntimeError, cv2.error) as error:
                # Preserve the recording in the manifest so the scorer can
                # include failed input observations in its denominator.
                record.update(status='failed', error=str(error))
            captured.append(record)
    finally:
        detector.close()
    index = output / 'manifest.jsonl'
    write_jsonl(index, captured)
    return dict(manifest=str(index.resolve()), recordings=len(captured),
                failed=sum(row['status'] == 'failed' for row in captured),
                seconds=monotonic() - started)
