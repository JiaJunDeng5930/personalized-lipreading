"""Capture a 25 Hz view of the mouth with temporally smoothed dlib landmarks."""
from __future__ import annotations

from hashlib import sha256 as hash_bytes
import json
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch

from .common import choose_device, read_jsonl, sha256, write_jsonl
from .duration_observations import _Appearance, _CANONICAL, _GEOMETRY_SIZE, _pack
from .spectre import FaceCropper
from .visual_ctc_workflow import _save


def sampling_clock(timestamps, fps, duration):
    """Assign the nearest distinct source observations to the 25 Hz clock."""
    t = np.asarray(timestamps, dtype=np.float64)
    if not len(t) or not np.isfinite(t).all() or (np.diff(t) < 0).any() or not np.isfinite(fps) or fps <= 0.:
        raise ValueError('Expected ordered frame timestamps and a positive video rate')
    unique, indices = np.unique(t, return_index=True)
    start = min(0., t[0])
    end = start + float(duration or 0.)
    if not np.isfinite(end) or end <= t[-1]:
        end = t[-1] + 1. / fps
    clock = start + np.arange(int(np.ceil((end - start) * 25. - 1.e-9))) / 25.
    right = np.searchsorted(unique, clock).clip(0, len(unique) - 1)
    left = (right - 1).clip(0)
    nearest = np.where(np.abs(clock - unique[left]) < np.abs(unique[right] - clock) - 1.e-9, left, right)
    selected = {}
    for target, source in enumerate(nearest):
        error = abs(unique[source] - clock[target])
        if error > min(.05, .75 / fps) + 1.e-9:
            continue
        frame = int(indices[source])
        if frame not in selected or error < abs(unique[source] - clock[selected[frame]]):
            selected[frame] = target
    return clock, selected, start, end


def _frames(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open video {path}')
        fps, expected = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield count, cap.get(cv2.CAP_PROP_POS_MSEC) / 1000., fps, frame
            count += 1
        if not count or (np.isfinite(expected) and count + .5 < expected):
            raise ValueError('Incomplete video decode')
    finally:
        cap.release()


def _features(row, cropper, stem, device, batch_size):
    path = row['video']
    timestamps = []
    for _, timestamp, fps, _ in _frames(path):
        timestamps.append(timestamp)
    clock, selected, start, end = sampling_clock(timestamps, fps, row.get('duration_seconds'))
    points = np.full((len(clock), 5, 2), np.nan, dtype=np.float32)
    rectangle, previous = None, -2
    for index, _, _, frame in _frames(path):
        if index not in selected:
            continue
        i = selected[index]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if rectangle is None or previous + 1 != i or i % cropper.stride == 0:
            rectangle = cropper.detect(rgb)
        previous = i
        if rectangle is not None:
            parts = cropper.predictor(rgb, rectangle).parts()
            points[i] = [(parts[k].x, parts[k].y) for k in (36, 45, 33, 48, 54)]

    valid = np.isfinite(points).all(axis=(1, 2))
    if not valid.any():
        raise ValueError('No visible mouth in the alternative capture')
    smoothed = points.copy()
    boundaries = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    for begin, stop in boundaries:
        for i in range(begin, stop):
            margin = min(6, i - begin, stop - i - 1)
            anchors = points[i-margin:i+margin+1].mean(0)
            smoothed[i] = anchors + (points[i].mean(0) - anchors.mean(0))

    appearance = _Appearance(stem, device, batch_size, .06)
    for index, _, _, frame in _frames(path):
        if index not in selected or not valid[selected[index]]:
            continue
        i = selected[index]
        anchors = smoothed[i]
        affine, _ = cv2.estimateAffinePartial2D(anchors, _CANONICAL, method=cv2.LMEDS)
        if affine is None or not np.isfinite(affine).all():
            continue
        corners = anchors[3:] @ affine[:, :2].T + affine[:, 2]
        x, y = np.round(np.clip(corners.mean(0), 48, 208)).astype(int)
        warped = cv2.warpAffine(frame, affine, (256, 256))
        patch = cv2.cvtColor(warped[y-48:y+48, x-48:x+48], cv2.COLOR_BGR2RGB)
        appearance.add(i, clock[i], patch)
    appearance.finish_run()
    features, visible = _pack(appearance.values, len(clock), appearance.size)
    if not visible.any():
        raise ValueError('No usable aligned mouth crops')
    return dict(timestamps=clock, start=start, end=end, appearance=features.astype('f2'), appearance_valid=visible,
                geometry=np.zeros((len(clock), _GEOMETRY_SIZE), dtype='f4'), geometry_valid=np.zeros(len(clock), bool))


@torch.inference_mode()
def capture(manifest, output, landmarks, stem, device='cpu', batch_size=8):
    if batch_size < 1:
        raise ValueError('Expected a positive stem batch size')
    started = monotonic()
    device = choose_device(device)
    frontend = torch.jit.load(str(stem), map_location=device).eval()
    cropper = FaceCropper(landmarks)
    provenance = dict(version='dlib-smoothed-25hz-v1', landmarks=sha256(landmarks), stem=sha256(stem))
    rows = []
    output = Path(output)
    for row in read_jsonl(manifest):
        record = dict(row)
        try:
            digest = sha256(row['video'])
            if row.get('video_sha256', digest) != digest:
                raise ValueError('The raw video differs from its manifest')
            metadata = json.dumps(dict(provenance, video_sha256=digest, duration_seconds=row.get('duration_seconds')), sort_keys=True)
            key = hash_bytes((row['id'] + '\0' + metadata).encode()).hexdigest()
            path = output / f'{key}.npz'
            if not path.exists():
                values = _features(row, cropper, frontend, device, batch_size)
                _save(path, lambda f: np.savez_compressed(f, **values, metadata=metadata))
            record.pop('error', None)
            record.update(status='ok', observations=str(path.resolve()))
        except (KeyError, OSError, ValueError, RuntimeError, cv2.error) as error:
            record.update(status='failed', error=str(error))
        rows.append(record)
    index = output / 'manifest.jsonl'
    write_jsonl(index, rows)
    return dict(manifest=str(index.resolve()), recordings=len(rows), failed=sum(r['status'] == 'failed' for r in rows),
                seconds=monotonic() - started)
