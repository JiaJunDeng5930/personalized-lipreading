"""Calibrate SPECTRE's bounded FLAME output head from one person's readings."""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .common import seed_all, sha256
from .joint import (BoundedExpressionHead, expression_checkpoint, forward_batch,
                    load_cached, load_expression_encoder)
from .model import ModelConfig, MotionCTC


@dataclass(frozen=True)
class PersonalExpressionConfig:
    steps: int = 200
    batch_size: int = 16
    head_learning_rate: float = 0.0001
    recognizer_learning_rate: float = 0.0
    limit_sd: float = 0.25
    jaw_limit_radians: float = 0.01
    geometry_weight: float = 0.1
    augment: bool = True
    seed: int = 6143
    budget_seconds: float = 300
    prompt_overhead_seconds: float = 1


def calibrate_expression(initial, spectre_path, rows, config: PersonalExpressionConfig,
                         device='cpu', progress=None):
    support = [row for row in rows if row['split'] == 'calibration']
    # DEFENSE: a public manifest may omit calibration or combine different people.
    if not support or len({row['speaker'] for row in support}) != 1:
        raise ValueError('Expression calibration requires one nonempty calibration speaker')
    # DEFENSE: a source base or a different person's model would invalidate the declared personal data budget.
    if set(initial['train_ids']) != {row['id'] for row in support}:
        raise ValueError('Initialize with a personal recognizer trained on exactly these calibration recordings')
    # DEFENSE: an already paired model consumes a different first-stage representation from the original caches.
    if initial.get('expression_checkpoint_sha256') is not None:
        raise ValueError('Expression calibration starts from an unmodified SPECTRE representation')
    # DEFENSE: the existing SPECTRE temporal encoder and this calibration objective require 25 Hz phoneme models.
    if (initial.get('schema') != 'lip3d.motion-ctc.v1' or initial['target'] != 'phoneme'
            or initial.get('frame_rate', 25) != 25):
        raise ValueError('Expression calibration requires a 25 Hz motion phoneme recognizer')
    positive = [config.limit_sd, config.jaw_limit_radians, config.budget_seconds]
    nonnegative = [config.head_learning_rate, config.recognizer_learning_rate,
                   config.geometry_weight, config.prompt_overhead_seconds]
    # DEFENSE: public optimization and bound values enter tensor divisions and an actual time budget.
    if (config.steps < 0 or config.batch_size < 1
            or any(not math.isfinite(x) or x <= 0 for x in positive)
            or any(not math.isfinite(x) or x < 0 for x in nonnegative)):
        raise ValueError('Invalid expression calibration optimization or budget')

    started = time.perf_counter()
    seed_all(config.seed)
    upstream_sha = sha256(spectre_path)
    encoder = load_expression_encoder(spectre_path)
    items = load_cached(support, encoder, initial['profile'], upstream_sha)
    recorded_seconds = sum(len(item[1]) / 25 for item in items)
    total_seconds = recorded_seconds + len(items) * config.prompt_overhead_seconds
    # DEFENSE: actual cache durations can be longer than the caller's planned reading durations.
    if total_seconds > config.budget_seconds + 1e-5:
        raise ValueError(f'Calibration time budget exceeded: {total_seconds:.3f}s > {config.budget_seconds:.3f}s')

    state = copy.deepcopy(initial)
    stats = {name: value.numpy() if isinstance(value, torch.Tensor) else value
             for name, value in state['stats'].items()}
    model = MotionCTC(ModelConfig(**state['config'])).to(device)
    model.load_state_dict(state['model'], strict=True)
    model.requires_grad_(config.recognizer_learning_rate > 0)
    model.train(config.recognizer_learning_rate > 0)
    limits = torch.as_tensor(stats['std']) * config.limit_sd
    limits[50:] = limits[50:].clamp(max=config.jaw_limit_radians)
    head = BoundedExpressionHead(encoder.layers[0], limits)
    encoder.layers = torch.nn.Sequential(head)
    encoder.to(device)
    optimizer = torch.optim.AdamW([
        {'params': head.delta.parameters(), 'lr': config.head_learning_rate},
        {'params': model.parameters(), 'lr': config.recognizer_learning_rate},
    ], weight_decay=0.0001)
    std = torch.as_tensor(stats['std'], device=device)
    order = np.random.default_rng(config.seed)
    trace = []
    training_started = time.perf_counter()
    for step in range(1, config.steps + 1):
        batch = [items[i] for i in order.choice(len(items), min(config.batch_size, len(items)), replace=False)]
        optimizer.zero_grad(set_to_none=True)
        _, nll, count, _, raw = forward_batch(
            batch, encoder, model, stats, state['with_deltas'], device, config.augment)
        reference = torch.cat([item[3] for item in batch]).to(device)
        geometry_loss = ((raw - reference) / std).square().mean()
        loss = nll / count + config.geometry_weight * geometry_loss
        # DEFENSE: an incompatible transcript or diverging update can produce nonfinite loss.
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite expression calibration loss at step {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(head.delta.parameters()) + list(model.parameters()), 5.0)
        optimizer.step()
        record = dict(step=step, ctc_nll_per_target=float(nll.detach()) / count,
                      geometry_rms_training_std=math.sqrt(float(geometry_loss.detach())))
        trace.append(record)
        if progress is not None:
            progress(record)
    training_seconds = time.perf_counter() - training_started
    model.eval()
    squared, jaw_squared, frames = 0.0, 0.0, 0
    max_fraction = 0.0
    with torch.no_grad():
        for offset in range(0, len(items), config.batch_size):
            batch = items[offset:offset + config.batch_size]
            _, _, _, _, raw = forward_batch(batch, encoder, model, stats, state['with_deltas'], device)
            difference = raw - torch.cat([item[3] for item in batch]).to(device)
            squared += ((difference / std) ** 2).sum().item()
            jaw_squared += difference[:, 50:].square().sum().item()
            frames += len(raw)
            max_fraction = max(max_fraction, float((difference.abs() / head.limit).max()))
    report = dict(config=asdict(config), speaker=support[0]['speaker'],
                  calibration_ids=[row['id'] for row in support], recordings=len(support),
                  recorded_seconds=recorded_seconds, total_calibration_seconds=total_seconds,
                  updates=config.steps, training_seconds=training_seconds,
                  total_seconds=time.perf_counter() - started,
                  spectre_sha256=upstream_sha,
                  geometry_rms_training_std=math.sqrt(squared / (frames * 53)),
                  jaw_delta_rms_degrees=math.degrees(math.sqrt(jaw_squared / (frames * 3))),
                  maximum_observed_fraction_of_coordinate_bound=max_fraction,
                  expression_parameters=sum(p.numel() for p in head.delta.parameters()),
                  recognizer_parameters_updated=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  selection='Fixed updates; only calibration data enters optimization', trace=trace)
    metadata = {key: value for key, value in report.items() if key != 'trace'}
    previous = state.pop('speaker_adaptation', None)
    if previous is not None:
        state['initial_personal_adaptation'] = previous
    for key in ('validation', 'validation_ids', 'epoch', 'manifest_sha256', 'initialization_sha256'):
        state.pop(key, None)
    state['model'] = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    state['personal_expression_calibration'] = metadata
    expression_metadata = {key: value for key, value in metadata.items() if key != 'spectre_sha256'}
    return state, expression_checkpoint(head, upstream_sha, expression_metadata), report
