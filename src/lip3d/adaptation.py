"""Fit one speaker from a bounded set of transcribed calibration recordings."""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import seed_all
from .data import MotionDataset, collate, fit_statistics, load_motion
from .model import ModelConfig, MotionCTC


@dataclass(frozen=True)
class AdaptationConfig:
    steps: int = 120
    batch_size: int = 16
    learning_rate: float = 0.001
    normalization: str = 'speaker'
    trainable: str = 'all'
    prior_strength: float = 0.0
    augment: bool = True
    word_aux: bool = False
    seed: int = 6143
    budget_seconds: float = 300.0
    prompt_overhead_seconds: float = 1.0


def adapt_checkpoint(base_state, rows, config: AdaptationConfig, device='cpu'):
    """Return a standard recognizer checkpoint without consulting query data.

    The update count is chosen on development speakers before deployment. The
    user's calibration data must not be enlarged by a hidden validation set.
    """
    support = [dict(row, split='train') for row in rows if row['split'] == 'calibration']
    # DEFENSE: a public manifest may omit calibration or mix recordings from different people.
    if not support or len({row['speaker'] for row in support}) != 1:
        raise ValueError('Speaker adaptation requires nonempty calibration data for exactly one speaker')
    # DEFENSE: requesting word supervision on transcript-only recordings must not silently train whole sentences instead.
    if config.word_aux and any(not row.get('word_spans') for row in support):
        raise ValueError('Word-aligned adaptation requires word_spans for every calibration recording')
    # DEFENSE: the public CLI can request invalid optimizer, sampler or time-budget values.
    if (config.steps < 0 or config.batch_size < 1 or not math.isfinite(config.learning_rate)
            or config.learning_rate <= 0 or not math.isfinite(config.prior_strength)
            or config.prior_strength < 0 or not math.isfinite(config.budget_seconds)
            or config.budget_seconds <= 0 or not math.isfinite(config.prompt_overhead_seconds)
            or config.prompt_overhead_seconds < 0):
        raise ValueError('Invalid speaker adaptation optimization or time budget')
    # DEFENSE: callable users, unlike argparse callers, can supply unsupported adaptation modes.
    if config.normalization not in {'speaker', 'source'} or config.trainable not in {'all', 'input'}:
        raise ValueError('Unknown speaker adaptation normalization or trainable parameters')
    # DEFENSE: the character baseline uses a different learning objective from this phoneme calibrator.
    if base_state.get('schema') != 'lip3d.motion-ctc.v1' or base_state['target'] != 'phoneme':
        raise ValueError('Speaker adaptation requires a motion phoneme checkpoint')

    started = time.perf_counter()
    frame_rate = base_state.get('frame_rate', 25.0)
    expression_sha = base_state.get('expression_checkpoint_sha256')
    recorded_seconds = 0.0
    for row in support:
        _, times = load_motion(row['features'], frame_rate, expression_sha)
        recorded_seconds += float(times[-1] - times[0] + 1 / frame_rate)
    total_seconds = recorded_seconds + len(support) * config.prompt_overhead_seconds
    # DEFENSE: actual extracted recording duration may exceed the planned prompt budget.
    if total_seconds > config.budget_seconds + 1e-5:
        raise ValueError(f'Calibration time budget exceeded: {total_seconds:.3f}s > {config.budget_seconds:.3f}s')

    seed_all(config.seed)
    state = copy.deepcopy(base_state)
    stats = (fit_statistics(support, frame_rate) if config.normalization == 'speaker' else
             {key: value.numpy() if isinstance(value, torch.Tensor) else value
              for key, value in base_state['stats'].items()})
    model = MotionCTC(ModelConfig(**state['config'])).to(device)
    model.load_state_dict(state['model'], strict=True)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(config.trainable == 'all' or name.startswith('project.'))
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    initial_parameters = [parameter.detach().clone() for parameter in parameters]
    dataset = MotionDataset(support, stats, target='phoneme', profile=state['profile'],
                            augment=config.augment, with_deltas=state['with_deltas'],
                            word_aux=config.word_aux, frame_rate=frame_rate,
                            expression_checkpoint_sha256=expression_sha)
    loader = DataLoader(dataset, batch_size=min(config.batch_size, len(dataset)),
                        shuffle=True, collate_fn=collate, num_workers=0)
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=0.0001)
    model.train()
    batches = iter(loader)
    trace = []
    for step in range(1, config.steps + 1):
        try:
            _, inputs, lengths, targets, target_lengths = next(batches)
        except StopIteration:
            batches = iter(loader)
            _, inputs, lengths, targets, target_lengths = next(batches)
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs.to(device), lengths.to(device))
        log_probs = logits.float().log_softmax(-1).transpose(0, 1)
        if logits.device.type == 'mps':
            # PyTorch's CTC operator has no MPS kernel; its CPU copy preserves gradients.
            log_probs = log_probs.cpu()
        target_device = log_probs.device
        loss = torch.nn.functional.ctc_loss(log_probs, targets.to(target_device), lengths.cpu(),
                                           target_lengths.cpu(), blank=0, reduction='sum',
                                           zero_infinity=False) / target_lengths.sum().item()
        ctc_loss = float(loss.detach())
        if config.prior_strength:
            prior = sum((parameter - initial).square().sum()
                        for parameter, initial in zip(parameters, initial_parameters))
            loss = loss + config.prior_strength * prior.to(loss.device)
        # DEFENSE: an incompatible transcript or diverging update can produce nonfinite CTC loss.
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite speaker adaptation loss at step {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 5.0)
        optimizer.step()
        trace.append(dict(step=step, ctc_nll_per_target=ctc_loss))

    state['model'] = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    state['stats'] = {key: torch.from_numpy(value.copy()) if isinstance(value, np.ndarray) else value
                      for key, value in stats.items()}
    # Source validation scores describe different weights and must not accompany the new model.
    for key in ('validation', 'validation_ids', 'epoch', 'manifest_sha256', 'initialization_sha256'):
        state.pop(key, None)
    state['train_ids'] = [row['id'] for row in support]
    report = dict(config=asdict(config), speaker=support[0]['speaker'],
                  calibration_ids=[row['id'] for row in support], recordings=len(support),
                  recorded_seconds=recorded_seconds,
                  prompt_overhead_seconds=len(support) * config.prompt_overhead_seconds,
                  total_calibration_seconds=total_seconds,
                  trainable_parameters=sum(parameter.numel() for parameter in parameters),
                  training_sequences=len(dataset), updates=config.steps,
                  training_seconds=time.perf_counter() - started,
                  normalization='calibration recordings only' if config.normalization == 'speaker' else 'source checkpoint',
                  selection='fixed update count; no query or held-out labels read', trace=trace)
    state['speaker_adaptation'] = {key: value for key, value in report.items() if key != 'trace'}
    return state, report
