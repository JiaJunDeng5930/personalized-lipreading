"""Train phoneme initializations for adaptation on a short reading session."""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .adaptation import AdaptationConfig, adapt_checkpoint
from .common import seed_all
from .data import MotionDataset, collate, fit_statistics
from .model import ModelConfig, MotionCTC


@dataclass(frozen=True)
class BaseTrainingConfig:
    method: str = 'supervised'
    episodes: int = 400
    support_size: int = 45
    budget_seconds: float = 180.0
    query_size: int = 24
    inner_steps: int = 10
    inner_word_aux: bool = False
    inner_learning_rate: float = 0.001
    learning_rate: float = 0.0003
    inner_batch_size: int = 16
    augment: bool = True
    seed: int = 6143


def _ctc_loss(model, batch, device):
    _, inputs, lengths, targets, target_lengths = batch
    logits = model(inputs.to(device), lengths.to(device))
    log_probs = logits.float().log_softmax(-1).transpose(0, 1)
    if logits.device.type == 'mps':
        log_probs = log_probs.cpu()
    loss = torch.nn.functional.ctc_loss(
        log_probs, targets.to(log_probs.device), lengths.cpu(), target_lengths.cpu(),
        blank=0, reduction='sum', zero_infinity=False,
    ) / target_lengths.sum().item()
    # DEFENSE: incompatible transcripts or diverging updates must not produce a successful checkpoint.
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite adaptable base CTC loss')
    return loss


def _state_with_weights(initial, model):
    return dict(initial, model={name: value.detach().cpu().clone()
                               for name, value in model.state_dict().items()})


def train_adaptable_base(initial, rows, config: BaseTrainingConfig, device='cpu', progress=None):
    """Use training speakers only; both methods retain the public recognizer format.

    An episode contains one person's disjoint support and query recordings.
    First-order MAML applies the query gradient at the adapted parameters to the
    initialization, omitting derivatives through the inner optimizer.
    """
    train = [row for row in rows if row['split'] == 'train']
    speakers = sorted({row['speaker'] for row in train})
    # DEFENSE: a public manifest without multiple training people cannot train cross-person adaptation.
    if len(speakers) < 2:
        raise ValueError('Adaptable base training requires at least two training speakers')
    # DEFENSE: a character or unrelated checkpoint does not define the requested phoneme objective.
    if initial.get('schema') != 'lip3d.motion-ctc.v1' or initial['target'] != 'phoneme':
        raise ValueError('Adaptable base training requires a motion phoneme checkpoint')
    # DEFENSE: public optimizer and sampling arguments must define finite positive work.
    if (config.method not in {'supervised', 'first-order-maml'} or config.episodes < 1
            or min(config.support_size, config.query_size, config.inner_batch_size) < 1
            or config.inner_steps < 1 or not math.isfinite(config.learning_rate)
            or config.learning_rate <= 0 or not math.isfinite(config.inner_learning_rate)
            or config.inner_learning_rate <= 0 or not math.isfinite(config.budget_seconds)
            or config.budget_seconds <= 0):
        raise ValueError('Invalid adaptable base training configuration')
    groups = {speaker: [row for row in train if row['speaker'] == speaker] for speaker in speakers}
    # DEFENSE: undersized speaker partitions cannot provide disjoint support and query recordings.
    if any(len(group) < config.support_size + config.query_size for group in groups.values()):
        raise ValueError('Every training speaker needs support_size + query_size distinct recordings')
    seed_all(config.seed)
    rng = np.random.default_rng(config.seed)
    started = time.perf_counter()
    model = MotionCTC(ModelConfig(**initial['config'])).to(device)
    model.load_state_dict(initial['model'], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=0.0001)
    frame_rate = initial.get('frame_rate', 25.0)
    expression_sha = initial.get('expression_checkpoint_sha256')
    if config.method == 'supervised':
        datasets = {
            speaker: MotionDataset(group, fit_statistics(group, frame_rate),
                                   profile=initial['profile'], augment=config.augment,
                                   with_deltas=initial['with_deltas'], frame_rate=frame_rate,
                                   expression_checkpoint_sha256=expression_sha)
            for speaker, group in groups.items()
        }
    trace = []
    for episode in range(config.episodes):
        speaker = speakers[episode % len(speakers)]
        group = groups[speaker]
        indices = rng.choice(len(group), config.support_size + config.query_size, replace=False)
        support = [dict(group[index], split='calibration') for index in indices[:config.support_size]]
        query = [group[index] for index in indices[config.support_size:]]
        optimizer.zero_grad(set_to_none=True)
        if config.method == 'first-order-maml':
            episode_state, adaptation = adapt_checkpoint(
                _state_with_weights(initial, model), support,
                AdaptationConfig(
                    steps=config.inner_steps, batch_size=config.inner_batch_size,
                    learning_rate=config.inner_learning_rate, normalization='speaker',
                    trainable='all', augment=config.augment, seed=config.seed + episode,
                    word_aux=config.inner_word_aux,
                    budget_seconds=config.budget_seconds, prompt_overhead_seconds=1,
                ), device,
            )
            adapted = MotionCTC(ModelConfig(**initial['config'])).to(device)
            adapted.load_state_dict(episode_state['model'], strict=True)
            adapted.train()
            dataset = MotionDataset(query, episode_state['stats'], profile=initial['profile'],
                                    with_deltas=initial['with_deltas'], frame_rate=frame_rate,
                                    expression_checkpoint_sha256=expression_sha)
            loss = _ctc_loss(adapted, collate([dataset[index] for index in range(len(dataset))]), device)
            loss.backward()
            for base_parameter, adapted_parameter in zip(model.parameters(), adapted.parameters()):
                base_parameter.grad = adapted_parameter.grad.detach().clone()
            inner_loss = adaptation['trace'][-1]['ctc_nll_per_target']
        else:
            model.train()
            dataset = datasets[speaker]
            loss = _ctc_loss(model, collate([dataset[index] for index in indices]), device)
            loss.backward()
            inner_loss = None
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        record = dict(episode=episode + 1, speaker=speaker, query_nll_per_target=float(loss.detach()),
                      inner_last_nll_per_target=inner_loss,
                      support_ids=[row['id'] for row in support], query_ids=[row['id'] for row in query],
                      seconds=time.perf_counter() - started)
        trace.append(record)
        if progress is not None:
            progress(record)
    state = _state_with_weights(initial, model)
    state.pop('speaker_adaptation', None)
    state['train_ids'] = [row['id'] for row in train]
    state['validation_ids'] = []
    state['epoch'] = None
    state['validation'] = None
    report = dict(config=asdict(config), training_speakers=speakers,
                  train_ids=state['train_ids'], recordings=len(train), episodes=config.episodes,
                  seconds=time.perf_counter() - started,
                  objective='query CTC after support adaptation' if config.method == 'first-order-maml'
                            else 'speaker-balanced supervised CTC',
                  normalization='support recordings only per episode' if config.method == 'first-order-maml'
                                else 'training recordings of each speaker',
                  selection='fixed training budget; validation and test rows unused', trace=trace)
    state['adaptable_base'] = {key: value for key, value in report.items() if key != 'trace'}
    return state, report
