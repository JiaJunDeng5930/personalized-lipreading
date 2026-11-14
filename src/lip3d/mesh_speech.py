"""Read speech features from real FLAME mouth motion using THUNDER's frozen prior."""
from __future__ import annotations

import importlib
import json
import math
from collections import Counter
from pathlib import Path
import sys
import time
import types

import numpy as np
import torch
from torch import nn

from .common import seed_all, sha256
from .data import collate, features, load_motion, training_features
from .flame_geometry import flame_vertices
from .model import ModelConfig, MotionCTC
from .phones import PHONE_SYMBOLS, encode_target


THUNDER_COMMIT = 'c5605dabe2e7c7e7dd1537e2fa166838522bbe3b'


def upstream_encoder(thunder_source):
    """Import the released ESPnet implementation without INFERNO's rendering stack."""
    package = Path(thunder_source) / 'models/mesh2speech/external/espnet'
    # DEFENSE: the public source argument must identify the released neural implementation.
    if not (package / 'nets/pytorch_backend/transformer/encoder.py').is_file():
        raise ValueError('Expected the THUNDER source checkout containing its ESPnet encoder')
    namespace = '_lip3d_mesh_espnet'
    module = types.ModuleType(namespace)
    module.__path__ = [str(package)]
    sys.modules[namespace] = module
    return importlib.import_module(namespace + '.nets.pytorch_backend.transformer.encoder').Encoder


def frame_mesh_encoder():
    """Published TFHP mapping from one canonical mouth mesh to 512 features."""
    layers = []
    for previous, width in [(858, 1024), (1024, 1024), (1024, 1024)]:
        layers.extend([nn.Linear(previous, width), nn.LayerNorm(width), nn.LeakyReLU(0.2)])
    layers.append(nn.Linear(1024, 512))
    return nn.Sequential(*layers)


def mesh_network(thunder_source):
    encoder_class = upstream_encoder(thunder_source)
    mlp = frame_mesh_encoder()
    # The upstream wrapper discards its image frontend before using these same layers.
    encoder = encoder_class(
        idim=-1, attention_dim=512, attention_heads=8, linear_units=2048,
        num_blocks=12, dropout_rate=0.1, positional_dropout_rate=0.1,
        attention_dropout_rate=0.1, input_layer=nn.Linear(512, 512),
        normalize_before=True, macaron_style=1, encoder_attn_layer_type='rel_mha',
        use_cnn_module=1, zero_triu=False, cnn_module_kernel=31,
        relu_type='swish', a_upsample_ratio=1,
    )
    return nn.ModuleDict(dict(mlp=mlp, encoder=encoder, unit=nn.Linear(512, 204)))


class MeshSpeechBackbone(nn.Module):
    """The released zero-shape TFHP mouth encoder, without audio synthesis heads."""

    def __init__(self, thunder_source, backbone, geometry):
        super().__init__()
        self.network = mesh_network(thunder_source)
        self.network.load_state_dict(torch.load(backbone, map_location='cpu', weights_only=True)['model'], strict=True)
        self.geometry = torch.load(geometry, map_location='cpu', weights_only=True)
        self.backbone_sha256 = sha256(backbone)
        self.geometry_sha256 = sha256(geometry)
        self.eval().requires_grad_(False)

    def mouth_vertices(self, raw):
        vertices = flame_vertices(raw, self.geometry)
        return vertices[:, self.geometry['mouth']].flatten(1)

    @torch.inference_mode()
    def extract(self, motion):
        raw, times = load_motion(motion, frame_rate=25)
        vertices = self.mouth_vertices(torch.from_numpy(raw))
        inputs = self.network['mlp'](vertices)[None].repeat_interleave(2, dim=1)
        valid = torch.ones(1, 1, inputs.shape[1], dtype=torch.bool)
        hidden, _ = self.network['encoder'].forward_after_frontend(inputs, valid)
        times = times[0] + np.arange(hidden.shape[1]) / 50
        return hidden[0].numpy(), times


def load_mesh_features(path, backbone_sha256=None, geometry_sha256=None):
    with np.load(path, allow_pickle=False) as archive:
        raw = archive['features'].astype(np.float32)
        times = archive['timestamps'].astype(np.float64)
        metadata = json.loads(str(archive['metadata']))
    # DEFENSE: an external cache with a different prior or malformed time axis cannot match the personal head.
    if (raw.ndim != 2 or raw.shape[1] != 512 or len(raw) < 10
            or times.shape != (len(raw),) or not np.isfinite(raw).all()
            or not np.isfinite(times).all() or not np.allclose(np.diff(times), 1 / 50)
            or (backbone_sha256 is not None and metadata['backbone_sha256'] != backbone_sha256)
            or (geometry_sha256 is not None and metadata['geometry_sha256'] != geometry_sha256)):
        raise ValueError(f'Invalid or incompatible mesh speech feature cache: {path}')
    return raw, times, metadata


class PhoneReadout(nn.Module):
    def __init__(self, kind='temporal'):
        super().__init__()
        self.kind = kind
        if kind == 'linear':
            self.model = nn.Linear(512, len(PHONE_SYMBOLS))
        elif kind == 'temporal':
            self.model = MotionCTC(ModelConfig(input_dim=1024, symbols=len(PHONE_SYMBOLS)))
        else:
            raise ValueError('Unknown mesh speech phone readout')

    def forward(self, inputs, lengths):
        return self.model(inputs) if self.kind == 'linear' else self.model(inputs, lengths)


class ReadingFeatures(torch.utils.data.Dataset):
    def __init__(self, rows, stats_by_speaker, word_aux, augment, backbone_sha256, with_deltas=False):
        self.stats_by_speaker = stats_by_speaker
        self.augment = augment
        self.with_deltas = with_deltas
        self.items = []
        for row in rows:
            raw, times, _ = load_mesh_features(row['mesh_features'], backbone_sha256)
            self.items.append((row, raw, np.asarray(encode_target(row['text'], 'phoneme', 'grid'))))
            if word_aux:
                for span in row['word_spans']:
                    lo = max(0, int(np.searchsorted(times, span['start'])) - 4)
                    hi = min(len(times), int(np.searchsorted(times, span['end'])) + 4)
                    target = np.asarray(encode_target(span['text'], 'phoneme', 'grid'))
                    # DEFENSE: externally aligned intervals may be too short for their repeated CTC labels.
                    if hi - lo < len(target) + int((target[1:] == target[:-1]).sum()):
                        raise ValueError(f'Impossible word alignment in {row["id"]}')
                    self.items.append((row, raw[lo:hi], target))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        row, raw, target = self.items[index]
        stats = self.stats_by_speaker[row['speaker']]
        if self.augment:
            required = len(target) + int((target[1:] == target[:-1]).sum())
            inputs = training_features(raw, stats, required, with_deltas=self.with_deltas)
        else:
            inputs = features(raw, stats, with_deltas=self.with_deltas)
        return row, torch.from_numpy(inputs), torch.from_numpy(target).long()


def feature_statistics(arrays):
    frames = np.concatenate(arrays)
    return dict(mean=frames.mean(0), std=frames.std(0).clip(1e-4))


def fit_phone_readout(rows, *, kind='temporal', steps=2400, learning_rate=0.001,
                     batch_size=16, budget_seconds=300, prompt_seconds=1, seed=6143,
                     word_aux=True, initialize_motion=None, initialize_readout=None,
                     training_split='calibration', progress=None):
    support = [row for row in rows if row['split'] == training_split]
    # DEFENSE: public manifests can omit the selected partition or mix calibration people.
    if not support or (training_split == 'calibration' and len({row['speaker'] for row in support}) != 1):
        raise ValueError('Expected nonempty source training or calibration for exactly one speaker')
    # DEFENSE: public numeric arguments define finite positive work and recording budgets.
    if (steps < 1 or batch_size < 1 or learning_rate <= 0 or not math.isfinite(learning_rate)
            or budget_seconds <= 0 or not math.isfinite(budget_seconds)
            or prompt_seconds < 0 or not math.isfinite(prompt_seconds)):
        raise ValueError('Invalid adaptation optimization or time budget')
    seed_all(seed)
    arrays, duration, signatures, groups = [], 0.0, set(), {}
    for row in support:
        raw, times, metadata = load_mesh_features(row['mesh_features'])
        arrays.append(raw)
        groups.setdefault(row['speaker'], []).append(raw)
        duration += times[-1] - times[0] + 1 / 50
        signatures.add((metadata['backbone_sha256'], metadata['geometry_sha256']))
    total_seconds = float(duration + len(support) * prompt_seconds)
    # DEFENSE: cached data from multiple upstream models cannot share a personal readout.
    if len(signatures) != 1:
        raise ValueError('Mixed mesh speech backbone versions')
    # DEFENSE: actual recording durations may exceed the planned five-minute reading budget.
    if training_split == 'calibration' and total_seconds > budget_seconds + 1e-5:
        raise ValueError(f'Calibration time budget exceeded: {total_seconds:.3f}s > {budget_seconds:.3f}s')
    backbone_sha256, geometry_sha256 = signatures.pop()
    stats = feature_statistics(arrays)
    stats_by_speaker = {speaker: feature_statistics(group) for speaker, group in groups.items()}
    del arrays, groups
    dataset = ReadingFeatures(support, stats_by_speaker, word_aux, True, backbone_sha256, kind == 'temporal')
    if training_split == 'train':
        counts = Counter(row['speaker'] for row, _, _ in dataset.items)
        sampler = torch.utils.data.WeightedRandomSampler(
            [1 / counts[row['speaker']] for row, _, _ in dataset.items], len(dataset), replacement=True)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, sampler=sampler, collate_fn=collate)
    else:
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate)
    model = PhoneReadout(kind).train()
    if initialize_motion is not None:
        initial = torch.load(initialize_motion, map_location='cpu', weights_only=True)
        # DEFENSE: a different network or alphabet cannot initialize this temporal phoneme readout.
        if (kind != 'temporal' or initial.get('schema') != 'lip3d.motion-ctc.v1'
                or initial['symbols'] != PHONE_SYMBOLS
                or {**initial['config'], 'input_dim': 1024} != vars(model.model.config)):
            raise ValueError('Incompatible temporal phoneme initialization')
        weights = model.model.state_dict()
        weights.update({name: tensor for name, tensor in initial['model'].items()
                        if name != 'project.0.weight'})
        model.model.load_state_dict(weights, strict=True)
    if initialize_readout is not None:
        initial = torch.load(initialize_readout, map_location='cpu', weights_only=True)
        # DEFENSE: a source readout must use the same 3D prior, geometry and temporal head.
        if (initial.get('schema') != 'lip3d.mesh-speech-phone.v1' or initial['kind'] != kind
                or initial['backbone_sha256'] != backbone_sha256
                or initial['geometry_sha256'] != geometry_sha256):
            raise ValueError('Incompatible source mesh speech readout')
        model.load_state_dict(initial['model'], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0001)
    batches = iter(loader)
    trace = []
    started = time.monotonic()
    for step in range(1, steps + 1):
        try:
            _, inputs, lengths, targets, target_lengths = next(batches)
        except StopIteration:
            batches = iter(loader)
            _, inputs, lengths, targets, target_lengths = next(batches)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs, lengths)
        loss = nn.functional.ctc_loss(logits.log_softmax(-1).transpose(0, 1), targets,
                                      lengths, target_lengths, reduction='sum', zero_infinity=False)
        loss = loss / target_lengths.sum()
        # DEFENSE: incompatible labels or diverging training must not produce a successful checkpoint.
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite mesh speech calibration loss at update {step}')
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            record = dict(step=step, ctc_nll_per_phone=float(loss.detach()), seconds=time.monotonic() - started)
            trace.append(record)
            if progress is not None:
                progress(record)
    report = dict(kind=kind, training_split=training_split, steps=steps,
                  speakers=sorted(stats_by_speaker), recordings=len(support),
                  learning_rate=learning_rate, batch_size=batch_size,
                  seed=seed, word_aux=word_aux, recorded_seconds=float(duration),
                  prompt_seconds=len(support) * prompt_seconds, total_calibration_seconds=total_seconds,
                  calibration_ids=[row['id'] for row in support] if training_split == 'calibration' else [],
                  source_ids=[row['id'] for row in support] if training_split == 'train' else [],
                  backbone_sha256=backbone_sha256, parameters=sum(p.numel() for p in model.parameters()),
                  geometry_sha256=geometry_sha256,
                  temporal_initialization_sha256=sha256(initialize_motion) if initialize_motion else None,
                  readout_initialization_sha256=sha256(initialize_readout) if initialize_readout else None,
                  training_seconds=time.monotonic() - started, trace=trace)
    if training_split == 'train':
        report.pop('total_calibration_seconds')
        report.pop('prompt_seconds')
    state = dict(schema='lip3d.mesh-speech-phone.v1', kind=kind, frame_rate=50,
                 model=model.state_dict(), stats={k: torch.from_numpy(v) for k, v in stats.items()},
                 symbols=PHONE_SYMBOLS, backbone_sha256=backbone_sha256,
                 geometry_sha256=geometry_sha256,
                 training={key: value for key, value in report.items() if key != 'trace'})
    return state, report
