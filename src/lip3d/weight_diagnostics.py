"""Controlled interventions on the existing temporal pronunciation checkpoint."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import time

import jiwer
import numpy as np
import torch

from .common import read_jsonl, save_json, sha256
from .ctc import collapse
from .data import features
from .mandarin import text_tokens
from .mandarin_temporal import build_mandarin_model
from .mandarin_training import load_observation


def load_model(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    # DEFENSE: the component intervention names below describe the temporal CTC
    # architecture; a recurrent checkpoint has different computation boundaries.
    if state.get('architecture') != 'temporal':
        raise ValueError('Weight diagnostics require a temporal Mandarin checkpoint')
    model = build_mandarin_model('temporal', state['config']).eval()
    model.load_state_dict(state['model'], strict=True)
    return state, model


def compatible(recipient, donor):
    # DEFENSE: shape-compatible networks with different output units or geometry
    # would make a parameter interchange change the task itself.
    for key in ('config', 'symbols', 'unit', 'geometry_identity'):
        if recipient[key] != donor[key]:
            raise ValueError(f'Checkpoint intervention mismatch: {key}')


def recordings(manifest, references, state):
    rows = read_jsonl(manifest)
    reference_rows = read_jsonl(references)
    texts = {row['id']: row['text'] for row in reference_rows}
    # DEFENSE: missing reference rows must not silently remove failed recordings
    # from a diagnostic metric or compare a different query set.
    if (not rows or len({r['id'] for r in rows}) != len(rows) or
            len(texts) != len(reference_rows) or set(texts) != {r['id'] for r in rows}):
        raise ValueError('Require nonempty unique observations and exactly matching references')
    stats = {k: v.numpy() if isinstance(v, torch.Tensor) else v for k, v in state['stats'].items()}
    lookup = {phone: index for index, phone in enumerate(state['symbols'])}
    result = []
    for row in rows:
        raw, _, identity = load_observation(row)
        # DEFENSE: a caller may provide observations from a different reconstruction.
        if identity != state['geometry_identity']:
            raise ValueError(f'Geometry identity mismatch: {row["id"]}')
        target = torch.tensor([lookup[p] for p in text_tokens(texts[row['id']], state['unit'])])
        result.append((row['id'], torch.from_numpy(features(raw, stats))[None], target))
    return result


def loss(logits, target):
    return torch.nn.functional.ctc_loss(logits.log_softmax(-1).transpose(0, 1), target,
        torch.tensor([logits.shape[1]]), torch.tensor([len(target)]),
        reduction='sum', zero_infinity=False)


@torch.inference_mode()
def measure(forward, data):
    totals = defaultdict(float)
    details = []
    for identity, x, target in data:
        logits = forward(x, torch.tensor([x.shape[1]]))
        lp = logits.log_softmax(-1)[0]
        hyp = collapse(lp.argmax(-1).tolist())
        edits = jiwer.process_words(' '.join(map(str, target.tolist())), ' '.join(map(str, hyp)))
        row = dict(id=identity, substitutions=edits.substitutions, deletions=edits.deletions,
            insertions=edits.insertions, reference_units=len(target), predicted_units=len(hyp),
            errors=edits.substitutions + edits.deletions + edits.insertions,
            nll=float(loss(logits, target)), frames=len(lp),
            blank_probability_sum=float(lp[:, 0].exp().sum()),
            entropy_sum=float(-(lp.exp() * lp).sum()))
        details.append(row)
        for key, value in row.items():
            if key != 'id':
                totals[key] += value
    result = {key: int(totals[key]) for key in ('errors', 'reference_units', 'predicted_units',
        'substitutions', 'deletions', 'insertions', 'frames')}
    result.update(unit_error_rate=totals['errors']/totals['reference_units'],
        nll_per_unit=totals['nll']/totals['reference_units'],
        mean_blank_probability=totals['blank_probability_sum']/totals['frames'],
        mean_frame_entropy=totals['entropy_sum']/totals['frames'], recordings=len(data), rows=details)
    return result


def boundaries(model):
    return ['project'] + [f'temporal.{i}' for i in range(len(model.temporal))]


@torch.inference_mode()
def state_norms(model, data):
    sums = {name: defaultdict(float) for name in boundaries(model) + ['head']}
    modules = dict(model.named_modules())

    def capture(name, output):
        value = output[0]
        sums[name]['l2'] += float(value.norm(dim=-1).sum())
        sums[name]['square'] += float(value.square().sum())
        sums[name]['frames'] += len(value)
        sums[name]['dimension'] = value.shape[-1]

    handles = [modules[name].register_forward_hook(
        lambda module, args, output, name=name: capture(name, output)) for name in sums]
    try:
        for _, x, _ in data:
            model(x, torch.tensor([x.shape[1]]))
    finally:
        for handle in handles:
            handle.remove()
    return {name: dict(mean_frame_l2=v['l2']/v['frames'],
            rms=(v['square']/v['frames']/v['dimension'])**.5) for name, v in sums.items()}


def compare(recipient_path, donor_path, manifest, references, output):
    started = time.perf_counter()
    recipient, model = load_model(recipient_path)
    donor, other = load_model(donor_path)
    compatible(recipient, donor)
    data = recordings(manifest, references, recipient)
    groups = boundaries(model) + ['head']
    conditions = [dict(name='recipient', metrics=measure(model, data)),
                  dict(name='donor_same_coordinates', metrics=measure(other, data))]
    norms = dict(recipient=state_norms(model, data), donor=state_norms(other, data))
    for name in groups:
        prefix = name + '.'
        weights = {k: donor['model'][k] if k.startswith(prefix) else v
                   for k, v in recipient['model'].items()}
        model.load_state_dict(weights, strict=True)
        conditions.append(dict(name='restore_weights:' + name, metrics=measure(model, data)))
    model.load_state_dict(recipient['model'], strict=True)
    recipient_modules, donor_modules = dict(model.named_modules()), dict(other.named_modules())
    for name in boundaries(model):
        def forward(x, lengths):
            observed = []
            hook = donor_modules[name].register_forward_hook(lambda module, args, out: observed.append(out))
            try:
                other(x, lengths)
            finally:
                hook.remove()
            hook = recipient_modules[name].register_forward_hook(lambda module, args, out: observed[0])
            try:
                return model(x, lengths)
            finally:
                hook.remove()
        conditions.append(dict(name='replace_activation:' + name, metrics=measure(forward, data)))
    report = dict(schema='lip3d.weight-interchange.v1',
        unit=recipient['unit'], normalization='Recipient statistics applied to both networks',
        meaning='Same-input parameter and activation interchange; donor is not assumed to be correct',
        recipient_sha256=sha256(recipient_path), donor_sha256=sha256(donor_path),
        manifest_sha256=sha256(manifest), reference_sha256=sha256(references),
        conditions=conditions, activation_norms=norms, seconds=time.perf_counter()-started)
    save_json(output, report)
    return report


def attribute(recipient_path, donor_path, manifest, references, output, steps=12):
    """Decompose a loss difference along a specified straight weight path."""
    # DEFENSE: zero integration samples leave an undefined attribution estimate.
    if steps < 1:
        raise ValueError('Attribution requires at least one integration sample')
    recipient, model = load_model(recipient_path)
    donor, _ = load_model(donor_path)
    compatible(recipient, donor)
    data = recordings(manifest, references, recipient)
    denominator = sum(len(target) for _, _, target in data)
    delta = {k: recipient['model'][k]-donor['model'][k] for k in recipient['model']}
    groups = boundaries(model) + ['head']
    contribution = dict.fromkeys(groups, 0.)
    path_losses = []
    for point in (np.arange(steps)+.5)/steps:
        model.load_state_dict({k: donor['model'][k]+float(point)*delta[k] for k in delta})
        model.zero_grad(set_to_none=True)
        value = 0.
        for _, x, target in data:
            term = loss(model(x, torch.tensor([x.shape[1]])), target)/denominator
            term.backward()
            value += float(term.detach())
        for name, parameter in model.named_parameters():
            group = next(g for g in groups if name.startswith(g+'.'))
            contribution[group] += float((parameter.grad*delta[name]).sum())/steps
        path_losses.append(value)
    model.load_state_dict(donor['model'])
    before = measure(model, data)
    model.load_state_dict(recipient['model'])
    after = measure(model, data)
    difference = after['nll_per_unit']-before['nll_per_unit']
    report = dict(schema='lip3d.weight-path-attribution.v1',
        recipient_sha256=sha256(recipient_path), donor_sha256=sha256(donor_path),
        manifest_sha256=sha256(manifest), reference_sha256=sha256(references),
        method='Midpoint integrated gradient along donor-to-recipient straight parameter path',
        interpretation='Path-dependent loss decomposition; parameter interchange separately measures causal effects',
        integration_steps=steps, contributions=contribution, path_losses=path_losses,
        actual_nll_difference=difference, attributed_sum=sum(contribution.values()),
        integration_residual=difference-sum(contribution.values()), before=before, after=after)
    save_json(output, report)
    return report


def edit(checkpoint, plan, output):
    state, _ = load_model(checkpoint)
    destination = Path(output)/'checkpoint.pt'
    # DEFENSE: an output directory equal to the source directory would overwrite
    # the baseline that an intervention must be compared against.
    if destination.resolve() == Path(checkpoint).resolve():
        raise ValueError('Interventions must use a new checkpoint path')
    edited = deepcopy(state)
    changes = []
    for operation in plan['operations']:
        names = operation['parameters']
        kind = operation['kind']
        # DEFENSE: an external plan with a typo must not report a successful no-op edit.
        if not names or any(name not in state['model'] for name in names):
            raise ValueError('Every edit must name existing model parameters')
        donor = None
        if kind == 'restore':
            donor, _ = load_model(operation['donor'])
            compatible(state, donor)
        elif kind in {'scale', 'scale_conv_neighbors'}:
            factor = float(operation['factor'])
            # DEFENSE: JSON permits nonfinite numbers, which would corrupt an exported checkpoint.
            if not np.isfinite(factor):
                raise ValueError('Finite weight multiplier required')
        else:
            # DEFENSE: an external plan may name an operation with no defined
            # weight transformation; it must not silently become a no-op.
            raise ValueError(f'Unknown edit kind: {kind}')
        for name in names:
            weight = edited['model'][name]
            if kind == 'restore':
                edited['model'][name] = donor['model'][name].clone()
            elif kind == 'scale':
                weight.mul_(factor)
            else:
                # DEFENSE: this operation targets the two neighboring taps of
                # the measured three-tap temporal convolution, not a linear layer.
                if weight.ndim != 3 or weight.shape[-1] != 3:
                    raise ValueError(f'Expected a three-tap convolution: {name}')
                weight[:, :, [0, 2]] *= factor
        changes.append(dict(operation, **({'donor_sha256':sha256(operation['donor'])} if donor else {})))
    differing = {name: int(torch.count_nonzero(edited['model'][name] != value))
                 for name, value in state['model'].items()}
    differing = {name: count for name, count in differing.items() if count}
    receipt = dict(schema='lip3d.explicit-weight-edit.v1', original_sha256=sha256(checkpoint),
        reason=plan['reason'], operations=changes, changed_parameters=differing,
        changed_scalars=sum(differing.values()), total_model_scalars=sum(v.numel() for v in state['model'].values()),
        normalization_changed=False, optimizer_used=False)
    edited['weight_intervention'] = receipt
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(edited, destination)
    receipt['checkpoint_sha256'] = sha256(destination)
    save_json(destination.parent/'edit.json', receipt)
    return receipt
