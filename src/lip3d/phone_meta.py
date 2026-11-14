"""Train IPA initializations against new sentences after a bounded reading session."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import jiwer
import numpy as np
import torch

from .common import read_jsonl, save_json, seed_all, sha256, write_jsonl
from .ctc import collapse
from .mandarin import label_version, symbols
from .mandarin_temporal import build_mandarin_model
from .mandarin_training import _batch, _load_items, _loss, _statistics


@dataclass(frozen=True)
class MetaConfig:
    method: str = 'first-order-maml'
    episodes: int = 400
    budget_seconds: float = 180.0
    prompt_overhead_seconds: float = 1.0
    query_size: int = 4
    inner_steps: int = 8
    inner_batch_size: int = 4
    inner_learning_rate: float = .001
    learning_rate: float = .0003
    inner_trainable: str = 'all'
    augment: bool = True
    seed: int = 6143


def _read_initial(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    # DEFENSE: a non-IPA or differently normalized external initializer changes
    # both the supervised labels and the coordinates used in every task.
    if (state['schema'] != 'lip3d.mandarin-ctc.v1' or state['unit'] != 'ipa'
            or state['symbols'] != symbols('ipa') or state['label_version'] != label_version('ipa')
            or state.get('source_normalization') != 'speaker'):
        raise ValueError('Expected a speaker-normalized IPA checkpoint')
    return state


def _model(state):
    model = build_mandarin_model(state['architecture'], state['config'])
    model.load_state_dict(state['model'], strict=True)
    return model


def _pairs(items, stats):
    return [(item['raw'], item['target'], stats) for item in items]


def _parameter_group(name):
    return '.'.join(name.split('.')[:2]) if name.startswith('temporal.') else name.split('.')[0]


def _weight_norms(before, model):
    squared = {}
    for name, value in model.named_parameters():
        group = _parameter_group(name)
        squared[group] = squared.get(group, 0.) + float((value.detach() - before[name]).square().sum())
    return {group: float(np.sqrt(total)) for group, total in squared.items()}


def _update_query_alignment(before, model):
    values = {}
    for name, parameter in model.named_parameters():
        group = _parameter_group(name)
        update, gradient = parameter.detach() - before[name], parameter.grad.detach()
        totals = values.setdefault(group, dict(dot=0., update_squared=0., gradient_squared=0.))
        totals['dot'] += float((update * gradient).sum())
        totals['update_squared'] += float(update.square().sum())
        totals['gradient_squared'] += float(gradient.square().sum())
    for totals in values.values():
        denominator = np.sqrt(totals['update_squared'] * totals['gradient_squared'])
        totals['cosine'] = totals['dot'] / denominator if denominator else None
    return values


@torch.no_grad()
def _diagnose(model, batch):
    model.eval()
    x, lengths, target, target_lengths = batch
    logits = model(x, lengths)
    log_probs = logits.log_softmax(-1)
    nll = torch.nn.functional.ctc_loss(log_probs.transpose(0, 1), target, lengths,
        target_lengths, blank=0, reduction='sum', zero_infinity=False) / target_lengths.sum()
    references, hypotheses = [], []
    offset = 0
    predicted = 0
    for i, (frames, units) in enumerate(zip(lengths.tolist(), target_lengths.tolist())):
        ref = target[offset:offset + units].tolist()
        hyp = collapse(logits[i, :frames].argmax(-1).tolist())
        references.append(' '.join(map(str, ref)))
        hypotheses.append(' '.join(map(str, hyp)))
        predicted += len(hyp)
        offset += units
    edits = jiwer.process_words(references, hypotheses)
    errors = edits.substitutions + edits.deletions + edits.insertions
    mask = torch.arange(logits.shape[1])[None] < lengths[:, None]
    probabilities = log_probs.exp()
    return dict(ctc_nll_per_phone=float(nll), phone_errors=errors,
        reference_phones=offset, phone_error_rate=errors / offset,
        predicted_phones=predicted,
        blank_argmax_fraction=float((logits.argmax(-1)[mask] == 0).float().mean()),
        mean_frame_entropy=float(-(probabilities * log_probs).sum(-1)[mask].mean()))


def _step(model, optimizer, batch):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = _loss(model, batch)
    # DEFENSE: a divergent optimizer or impossible external transcript must not
    # produce a successful learned checkpoint.
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite IPA training loss')
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    optimizer.step()
    return float(loss.detach()), float(gradient_norm)


def _calibrate(model, support, stats, config, rng, batch_indices=None):
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(config.inner_trainable == 'all' or name.startswith('head.'))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                 lr=config.inner_learning_rate, weight_decay=.0001)
    batches = batch_indices if batch_indices is not None else [
        rng.choice(len(support), min(config.inner_batch_size, len(support)), replace=False)
        for _ in range(config.inner_steps)]
    losses, gradient_norms = [], []
    for indices in batches:
        selected = [support[int(i)] for i in indices]
        loss, norm = _step(model, optimizer, _batch(_pairs(selected, stats), config.augment))
        losses.append(loss)
        gradient_norms.append(norm)
    # Query gradients train the whole initialization, including components held
    # fixed during head-only personal calibration.
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return losses, gradient_norms


def _validate_config(config):
    # DEFENSE: CLI budgets and learning rates must describe finite bounded work.
    if (config.method not in {'first-order-maml', 'supervised'} or config.episodes < 1
            or min(config.query_size, config.inner_steps, config.inner_batch_size) < 1
            or config.inner_trainable not in {'all', 'head'}
            or not np.isfinite([config.budget_seconds, config.prompt_overhead_seconds,
                                config.inner_learning_rate, config.learning_rate]).all()
            or config.budget_seconds <= 0 or config.prompt_overhead_seconds < 0
            or min(config.inner_learning_rate, config.learning_rate) <= 0):
        raise ValueError('Invalid episodic training configuration')


def _task(group, config, rng):
    order = rng.permutation(len(group))
    query = [group[int(i)] for i in order[:config.query_size]]
    support, charged = [], 0.
    for index in order[config.query_size:]:
        item = group[int(index)]
        cost = item['seconds'] + config.prompt_overhead_seconds
        if charged + cost <= config.budget_seconds + 1e-6:
            support.append(item)
            charged += cost
    # DEFENSE: an external budget smaller than every available reading cannot
    # define a calibration task; never replace it with query observations.
    if not support:
        raise ValueError('No support reading fits the episode budget')
    return support, query, charged


def train(manifest, initialize, output, config=MetaConfig()):
    _validate_config(config)
    initial = _read_initial(initialize)
    # DEFENSE: source meta-training must not continue a personal model whose
    # hidden calibration readings would contaminate new-person evaluation.
    if initial.get('normalization_reading_ids') is not None:
        raise ValueError('Meta-training requires a source initializer')
    selected = [row for row in read_jsonl(manifest) if row['split'] == 'train']
    speakers = sorted({row['speaker'] for row in selected})
    # DEFENSE: a source manifest with fewer than two people does not supply the
    # cross-person learning tasks required by this public training command.
    if len(speakers) < 2:
        raise ValueError('At least two source speakers are required')
    items = _load_items(selected, 'ipa', initial['symbols'], initial['geometry_identity'])
    groups = {speaker: [item for item in items if item['row']['speaker'] == speaker]
              for speaker in speakers}
    # DEFENSE: insufficient distinct recordings cannot form disjoint support and query sets.
    if any(len(group) <= config.query_size for group in groups.values()):
        raise ValueError('Each source speaker needs more recordings than query_size')
    seed_all(config.seed)
    rng = np.random.default_rng(config.seed)
    model, adapted = _model(initial), _model(initial)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=.0001)
    started = time.perf_counter()
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    trace = []

    def persist(name, episodes):
        state = dict(initial, model={k: v.detach().clone() for k, v in model.state_dict().items()},
            training_ids=[row['id'] for row in selected], manifest_sha256=sha256(manifest),
            initializer_sha256=sha256(initialize), completed_steps=episodes,
            meta_training=dict(config=asdict(config), episodes=episodes,
                objective='post-calibration query CTC' if config.method == 'first-order-maml'
                          else 'ordinary supervised support and query CTC',
                source_speakers=speakers))
        temporary = out / (name + '.tmp.pt')
        torch.save(state, temporary)
        temporary.replace(out / (name + '.pt'))
        return state

    for episode in range(config.episodes):
        speaker = speakers[episode % len(speakers)]
        support, query, charged = _task(groups[speaker], config, rng)
        stats = _statistics(support)
        query_batch = _batch(_pairs(query, stats), False)
        before = _diagnose(model, query_batch)
        starting = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        indices = [rng.choice(len(support), min(config.inner_batch_size, len(support)), replace=False)
                   for _ in range(config.inner_steps)]
        if config.method == 'first-order-maml':
            adapted.load_state_dict(model.state_dict())
            support_losses, support_gradients = _calibrate(adapted, support, stats, config, rng, indices)
            after = _diagnose(adapted, query_batch)
            inner_changes = _weight_norms(starting, adapted)
            adapted.train()
            adapted.zero_grad(set_to_none=True)
            query_loss = _loss(adapted, query_batch)
            # DEFENSE: real CTC optimization may diverge; do not copy invalid gradients.
            if not torch.isfinite(query_loss):
                raise ValueError('Nonfinite post-calibration query loss')
            query_loss.backward()
            update_query_alignment = _update_query_alignment(starting, adapted)
            optimizer.zero_grad(set_to_none=True)
            # First-order MAML omits the inner optimizer Jacobian. It uses the
            # query gradient at the adapted weights to update the initialization.
            for parameter, adapted_parameter in zip(model.parameters(), adapted.parameters()):
                parameter.grad = adapted_parameter.grad.detach().clone()
            query_gradient = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.))
            optimizer.step()
        else:
            support_losses, support_gradients = [], []
            for picked in indices:
                batch = _batch(_pairs([support[int(i)] for i in picked], stats), config.augment)
                loss, norm = _step(model, optimizer, batch)
                support_losses.append(loss)
                support_gradients.append(norm)
            after = _diagnose(model, query_batch)
            inner_changes = _weight_norms(starting, model)
            query_loss, query_gradient = _step(model, optimizer, query_batch)
            update_query_alignment = None
        record = dict(episode=episode + 1, speaker=speaker,
            support_ids=[item['row']['id'] for item in support],
            query_ids=[item['row']['id'] for item in query],
            support_recorded_seconds=sum(item['seconds'] for item in support),
            support_prompt_seconds=len(support) * config.prompt_overhead_seconds,
            support_charged_seconds=charged, support_frames=stats['frames'],
            support_mean=stats['mean'].tolist(), support_std=stats['std'].tolist(),
            query_before=before, query_after=after,
            query_loss_reduction=before['ctc_nll_per_phone'] - after['ctc_nll_per_phone'],
            query_phone_error_reduction=before['phone_error_rate'] - after['phone_error_rate'],
            inner_losses=support_losses, inner_gradient_norms=support_gradients,
            query_gradient_norm=query_gradient, inner_update_norms=inner_changes,
            inner_update_query_gradient_alignment=update_query_alignment,
            base_update_norms=_weight_norms(starting, model),
            gradient_evaluations=config.inner_steps + 1, seconds=time.perf_counter() - started)
        trace.append(record)
        with (out / 'episodes.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
        if episode == 0 or (episode + 1) % 25 == 0:
            print({key: record[key] for key in ('episode', 'speaker', 'query_after', 'seconds')}, flush=True)
        # DEFENSE: previous real training was interrupted by the memory limit;
        # an atomic rolling checkpoint bounds lost work while keeping one copy.
        if (episode + 1) % 50 == 0:
            persist('latest', episode + 1)
    state = persist('checkpoint', config.episodes)
    write_jsonl(out / 'episodes.jsonl', trace)
    report = dict(config=asdict(config), objective=state['meta_training']['objective'],
        source_speakers=speakers, source_ids=state['training_ids'], source_recordings=len(items),
        source_recorded_seconds=sum(item['seconds'] for item in items),
        total_gradient_evaluations=config.episodes * (config.inner_steps + 1),
        source_manifest_sha256=sha256(manifest), initialization_sha256=sha256(initialize),
        checkpoint_sha256=sha256(out / 'checkpoint.pt'), seconds=time.perf_counter() - started,
        normalization='Support recordings only for both support and query in each episode',
        selection='No held-out speaker or query used for source training')
    save_json(out / 'run.json', report)
    return report


def adapt(manifest, initialize, output, steps=None, budget_seconds=None):
    initial = _read_initial(initialize)
    config = MetaConfig(**initial['meta_training']['config'])
    if steps is not None:
        config = MetaConfig(**(asdict(config) | {'inner_steps': steps}))
    if budget_seconds is not None:
        config = MetaConfig(**(asdict(config) | {'budget_seconds': budget_seconds}))
    _validate_config(config)
    selected = [row for row in read_jsonl(manifest) if row['split'] == 'calibration']
    # DEFENSE: missing or multiple people's readings do not define one personal calibration.
    if not selected or len({row['speaker'] for row in selected}) != 1:
        raise ValueError('Calibration requires one nonempty speaker reading set')
    previous_readings = initial.get('normalization_reading_ids')
    # DEFENSE: continuing a personal model on different recordings would silently
    # accumulate more material than the recorded calibration budget.
    if previous_readings is not None and set(previous_readings) != {row['id'] for row in selected}:
        raise ValueError('Personal continuation requires the same calibration reading set')
    items = _load_items(selected, 'ipa', initial['symbols'], initial['geometry_identity'])
    recorded = sum(item['seconds'] for item in items)
    charged = recorded + len(items) * config.prompt_overhead_seconds
    # DEFENSE: external manifests may exceed the promised reading duration.
    if charged > config.budget_seconds + 1e-5:
        raise ValueError('Calibration time budget exceeded')
    seed_all(config.seed)
    rng = np.random.default_rng(config.seed)
    model = _model(initial)
    starting = {name: value.detach().clone() for name, value in model.named_parameters()}
    stats = _statistics(items)
    started = time.perf_counter()
    losses, gradients = _calibrate(model, items, stats, config, rng)
    state = dict(initial, model={k: v.detach().clone() for k, v in model.state_dict().items()},
        stats={k: torch.from_numpy(v.copy()) if isinstance(v, np.ndarray) else v
               for k, v in stats.items()},
        training_ids=[row['id'] for row in selected], normalization_reading_ids=[row['id'] for row in selected],
        manifest_sha256=sha256(manifest), base_sha256=sha256(initialize), completed_steps=config.inner_steps,
        personal_calibration=dict(config=asdict(config), recorded_seconds=recorded,
            charged_seconds=charged, update_norms=_weight_norms(starting, model)))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(state, out / 'checkpoint.pt')
    report = dict(unit='ipa', config=asdict(config), training_ids=state['training_ids'],
        recorded_seconds=recorded, prompt_overhead_seconds=len(items) * config.prompt_overhead_seconds,
        total_calibration_seconds=charged, inner_losses=losses, gradient_norms=gradients,
        update_norms=state['personal_calibration']['update_norms'],
        seconds=time.perf_counter() - started, base_sha256=sha256(initialize),
        manifest_sha256=sha256(manifest), checkpoint_sha256=sha256(out / 'checkpoint.pt'))
    save_json(out / 'run.json', report)
    return report
