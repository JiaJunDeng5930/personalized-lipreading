import json
import numpy as np
import torch
from torch.utils.data import Dataset
from .phones import encode_target
from .common import MIN_MOTION_FRAMES

def load_motion(path, frame_rate=25.0, expression_checkpoint_sha256=None):
    with np.load(path, allow_pickle=False) as z:
        if expression_checkpoint_sha256 is not None:
            # DEFENSE: inference or continued training can otherwise pair a joint recognizer with an unrelated expression head.
            if 'metadata' not in z or json.loads(str(z['metadata'])).get('expression_checkpoint_sha256') != expression_checkpoint_sha256:
                raise ValueError('Motion/expression checkpoint mismatch: re-extract with the paired expression checkpoint')
        exp = np.asarray(z['expression'], np.float32)
        pose = np.asarray(z['pose'], np.float32)
        times = np.asarray(z['timestamps'], np.float64)
    # DEFENSE: --motion accepts external NPZ files; malformed arrays cannot define FLAME motion.
    if exp.ndim != 2 or exp.shape[1] != 50 or pose.shape != (len(exp), 6):
        raise ValueError(f'Invalid FLAME shapes: {path}')
    # DEFENSE: timestamps from external extractors must define a finite increasing time axis.
    if times.shape != (len(exp),) or len(exp) < MIN_MOTION_FRAMES or not np.isfinite(times).all() or (not (np.diff(times) > 0).all()):
        raise ValueError('Invalid times')
    # DEFENSE: nonfinite external coefficients would contaminate every posterior probability.
    if not np.isfinite(exp).all() or not np.isfinite(pose).all():
        raise ValueError('Nonfinite motion')
    raw = np.concatenate([exp, pose[:, 3:]], 1)
    grid = times[0] + np.arange(int(np.floor((times[-1] - times[0]) * frame_rate + 1e-6)) + 1) / frame_rate
    if len(grid) == len(times) and np.allclose(grid, times, rtol=0, atol=1e-6):
        return raw, times
    # Sequence models learn durations in frames; external motion must use the checkpoint's rate.
    return np.stack([np.interp(grid, times, column) for column in raw.T], axis=1).astype(np.float32), grid


def motion_observation_support(path, clock):
    """An interpolated observation needs both of its originating detections."""
    with np.load(path, allow_pickle=False) as cache:
        if 'detector_status' not in cache:
            return None
        original = cache['timestamps']
        status = cache['detector_status']
    if original.shape != status.shape or not np.isin(status, (1, 0, -2)).all():
        raise ValueError(f'Invalid motion detector status: {path}')
    if clock.shape == original.shape and np.allclose(clock, original, rtol=0, atol=1.e-6):
        return status == 1
    return np.interp(clock, original, (status != 1).astype(float)) <= 1.e-7


def fit_statistics(rows, frame_rate=25.0):
    if not rows or any((r['split'] != 'train' for r in rows)):
        raise ValueError('Use training data only for normalization')
    total = np.zeros(53)
    sq = np.zeros(53)
    count = 0
    for r in rows:
        x, _ = load_motion(r['features'], frame_rate)
        x = x.astype(np.float64)
        total += x.sum(0)
        sq += (x * x).sum(0)
        count += len(x)
    mean = total / count
    std = np.sqrt(np.maximum(sq / count - mean * mean, 0))
    return dict(mean=mean.astype(np.float32), std=np.maximum(std, 0.0001).astype(np.float32), frames=count)

def features(x, stats, with_deltas=True):
    tensor_input = isinstance(x, torch.Tensor)
    if tensor_input:
        x = x.float()
        mean, std = (torch.as_tensor(stats[k], dtype=x.dtype, device=x.device) for k in ('mean', 'std'))
        concatenate, zeros_like = torch.cat, torch.zeros_like
    else:
        mean, std = (np.asarray(stats[k]) for k in ('mean', 'std'))
        concatenate, zeros_like = np.concatenate, np.zeros_like
    x = (x - mean) / std
    if with_deltas:
        x = concatenate([x, concatenate([zeros_like(x[:1]), x[1:] - x[:-1]], 0)], 1)
    return x.float() if tensor_input else x.astype(np.float32)

def resample_frames(x, length):
    """Change speaking speed while preserving the motion's endpoints."""
    tensor_input = isinstance(x, torch.Tensor)
    old_length = len(x)
    if length != old_length:
        if tensor_input:
            x = torch.nn.functional.interpolate(x.float().T[None], size=length, mode='linear', align_corners=True)[0].T
        else:
            grid = np.linspace(0, old_length - 1, length)
            x = np.stack([np.interp(grid, np.arange(old_length), column) for column in x.T], axis=1).astype(np.float32)
    return x

def training_features(x, stats, minimum_frames, with_deltas=True, speed_jitter=0.1, time_mask=2,
                      observation_support=None):
    """Apply the same motion augmentation before either recognizer or joint training."""
    tensor_input = isinstance(x, torch.Tensor)
    length = max(minimum_frames, round(len(x) / np.random.uniform(1 - speed_jitter, 1 + speed_jitter)))
    x = resample_frames(x, length)
    if observation_support is not None:
        missing = (~observation_support).astype(np.float32)[:, None]
        observation_support = resample_frames(missing, length)[:, 0] <= 1.e-7
    noise = np.random.normal(size=x.shape).astype(np.float32)
    if tensor_input:
        noise = torch.as_tensor(noise, device=x.device)
        std = torch.as_tensor(stats['std'], dtype=torch.float32, device=x.device)
    else:
        std = np.asarray(stats['std'])
    x = features(x + noise * std * 0.015, stats, with_deltas)
    if time_mask:
        width = np.random.randint(min(time_mask, len(x)) + 1)
        start = np.random.randint(len(x) - width + 1)
        if tensor_input:
            mask = torch.arange(len(x), device=x.device)
            x = x.masked_fill(((mask >= start) & (mask < start + width))[:, None], 0)
        else:
            x[start:start + width] = 0
        if observation_support is not None:
            observation_support[start:start + width] = False
    if observation_support is not None:
        return x, observation_support
    return x

class MotionDataset(Dataset):

    def __init__(self, rows, stats, target='phoneme', profile='english', augment=False, with_deltas=True, word_aux=False, frame_rate=25.0, speed_jitter=0.1, time_mask=2, expression_checkpoint_sha256=None):
        self.items = []
        self.stats = stats
        self.augment = augment
        self.with_deltas = with_deltas
        self.speed_jitter = speed_jitter
        self.time_mask = time_mask
        for row in rows:
            x, times = load_motion(row['features'], frame_rate, expression_checkpoint_sha256)
            y = encode_target(row['text'], target, profile)
            self.add(row, x, y)
            if word_aux:
                # DEFENSE: auxiliary alignment labels are available only for training examples.
                if row['split'] != 'train':
                    raise ValueError('Word boundaries may only supervise training')
                for span in row.get('word_spans', []):
                    lo = max(0, int(np.searchsorted(times, span['start'])) - 2)
                    hi = min(len(x), int(np.searchsorted(times, span['end'])) + 2)
                    wy = encode_target(span['text'], target, profile)
                    # DEFENSE: imported word intervals can be shorter than a legal CTC alignment.
                    if hi - lo >= len(wy) + sum((a == b for a, b in zip(wy, wy[1:]))):
                        self.add(dict(row, text=span['text']), x[lo:hi], wy)

    def add(self, row, x, y):
        # DEFENSE: imported transcripts can exceed the number of legal CTC emissions.
        if not y or len(y) + sum((a == b for a, b in zip(y, y[1:]))) > len(x):
            raise ValueError(f"CTC impossible: {row['id']}")
        self.items.append((row, x, np.asarray(y, np.int64)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        row, x, y = self.items[i]
        if self.augment:
            required = len(y) + int((y[1:] == y[:-1]).sum())
            x = training_features(x, self.stats, required, self.with_deltas, self.speed_jitter, self.time_mask)
        else:
            x = features(x, self.stats, self.with_deltas)
        return (row, torch.from_numpy(x), torch.from_numpy(y))

def collate(batch):
    rows, xs, ys = zip(*batch)
    return (list(rows), torch.nn.utils.rnn.pad_sequence(xs, batch_first=True), torch.tensor([len(x) for x in xs]), torch.cat(ys), torch.tensor([len(y) for y in ys]))
