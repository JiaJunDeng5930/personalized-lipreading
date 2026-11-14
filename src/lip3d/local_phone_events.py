"""Personal IPA distributions with an independent continuous firing rate.

CIF (Dong and Xu, 2020, arXiv:1905.11235) separates token quantity from
identity. Here only local motion supplies either quantity or phone identity;
there is no autoregressive decoder or learned phone-transition model.
"""
from __future__ import annotations

from dataclasses import asdict
from copy import deepcopy
from pathlib import Path
import json
import time

import jiwer
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import read_jsonl, save_json, seed_all, write_jsonl
from .data import load_motion
from .local_phone_learning import LocalConfig, LocalRidgePhones, motion_features, statistics
from .mandarin import symbols, text_tokens


def reading_intervals(item):
    centers = item['token_centers_frames']
    edges = torch.cat([centers[:1] - (centers[1:2] - centers[:1]) / 2,
                       (centers[:-1] + centers[1:]) / 2,
                       centers[-1:] + (centers[-1:] - centers[-2:-1]) / 2])
    edges = edges.clamp(-.5, len(item['raw']) - .5)
    frame = torch.arange(len(item['raw']))
    overlap = (torch.minimum(edges[1:, None], frame[None] + .5) -
               torch.maximum(edges[:-1, None], frame[None] - .5)).clamp_min(0)
    weights = overlap / overlap.sum(-1, keepdim=True)
    return weights, weights.sum(0)


def integrate(hidden, rate, count=None):
    """Integrate each unit of cumulative rate, including split frame intervals."""
    if count is None:
        count = int(torch.floor(rate.sum() + .5))
    else:
        rate = rate * (count / rate.sum())
    end = rate.cumsum(0)
    start = end - rate
    token = torch.arange(count, device=hidden.device, dtype=hidden.dtype)
    overlap = (torch.minimum(end[None], token[:, None] + 1) -
               torch.maximum(start[None], token[:, None])).clamp_min(0)
    weights = overlap / overlap.sum(-1, keepdim=True)
    return weights @ hidden, weights


class LocalPhoneEvents(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.phones = LocalRidgePhones(config)
        self.quantity = nn.Linear(config.width + 1, 1, bias=False)
        nn.init.zeros_(self.quantity.weight)

    def rate(self, hidden, offset):
        # At 25 Hz, neighboring phones can occupy less than one frame. A
        # positive count density permits multiple fires within that frame.
        return F.softplus(self.quantity(hidden).squeeze(-1) + offset)

    def personal_rate_offset(self, hidden, target_count):
        log_rate = self.quantity(hidden).squeeze(-1)
        offset = hidden.new_zeros(())
        for _ in range(6):
            value = log_rate + offset
            offset = offset - (F.softplus(value).sum() - target_count) / value.sigmoid().sum()
        return offset

    def personal_identity(self, hidden, target):
        counts = torch.bincount(target, minlength=self.config.classes).to(hidden.dtype)
        class_weights = (counts.sum() + len(counts)) / (len(counts) * (counts + 1))
        row_weights = class_weights[target]
        normalizer = row_weights.sum()
        labels = F.one_hot(target, self.config.classes).to(hidden.dtype)
        scale = self.phones.log_scale.exp()
        penalty = 2 * self.phones.log_ridge.exp() / self.config.classes
        identity = torch.eye(hidden.shape[-1], device=hidden.device, dtype=hidden.dtype)
        weight = self.phones.prior
        # A probability-space ridge fit followed by softmax underfit even the
        # known personal readings. Class-block Newton steps fit the actual
        # categorical likelihood, and differentiate through that same update.
        for _ in range(self.config.inner_steps):
            probability = (scale * (hidden @ weight)).softmax(-1)
            gradient = scale * hidden.T @ (row_weights[:, None] * (probability-labels)) / normalizer
            gradient = gradient + penalty * (weight-self.phones.prior)
            curvature = row_weights[:, None] * probability * (1-probability)
            hessian = scale.square() * torch.einsum('ni,nc,nj->cij',
                hidden, curvature, hidden) / normalizer + penalty * identity
            step = torch.linalg.solve(hessian, gradient.T[:, :, None]).squeeze(-1).T
            weight = weight - .5 * step
        return weight


def load_readings(path):
    items = torch.load(path, map_location='cpu', weights_only=True)['items']
    for item in items:
        item['pool'], item['density'] = reading_intervals(item)
    return items


def initialize(path, blocks=3, inner_steps=3):
    state = torch.load(path, map_location='cpu', weights_only=True)
    config = LocalConfig(input_dim=state['config']['input_dim'], width=state['config']['width'],
                         blocks=blocks, classes=len(symbols('ipa')) - 1,
                         inner_steps=inner_steps)
    model = LocalPhoneEvents(config)
    parameters = model.phones.state_dict()
    donor = {key: value for key, value in state['model'].items()
             if key.startswith(('project.', 'temporal.')) and key in parameters}
    model.phones.load_state_dict(donor, strict=False)
    return model


def encode_readings(model, items, stats):
    return [model.phones.encode(motion_features(item['raw'], stats)[None])[0] for item in items]


def support_readout(model, items, hidden):
    pooled = torch.cat([item['pool'] @ h for item, h in zip(items, hidden)])
    target = torch.cat([item['target'] - 1 for item in items])
    personal = model.personal_identity(pooled, target)
    offset = model.personal_rate_offset(torch.cat(hidden), len(target))
    return personal, offset


def quantity_loss(rate, item):
    local = F.poisson_nll_loss(rate, item['density'], log_input=False)
    timing = F.smooth_l1_loss(rate.cumsum(0), item['density'].cumsum(0))
    return local + .1 * timing


def train(prepared, initialize_from, output, episodes=600, warmup=200, blocks=3,
          inner_steps=3, learning_rate=.0003, budget_seconds=180., seed=6143):
    started = time.perf_counter()
    seed_all(seed)
    rng = np.random.default_rng(seed)
    items = load_readings(prepared)
    people = sorted({item['speaker'] for item in items})
    groups = {p: [x for x in items if x['speaker'] == p] for p in people}
    model = initialize(initialize_from, blocks, inner_steps)
    counts = torch.bincount(torch.cat([x['target'] - 1 for x in items]),
                            minlength=model.config.classes).float()
    weights = (counts.sum() + len(counts)) / (len(counts) * (counts + 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    trace = []
    for step in range(warmup + episodes):
        own = groups[people[int(rng.integers(len(people)))]]
        order = rng.permutation(len(own))
        queries = [own[int(i)] for i in order[:2]]
        support, seconds = [], 0.
        for index in order[2:]:
            item = own[int(index)]
            if seconds + item['seconds'] + 1 <= budget_seconds:
                support.append(item)
                seconds += item['seconds'] + 1
        stats = statistics(support)
        hidden = encode_readings(model, support, stats)
        optimizer.zero_grad(set_to_none=True)
        if step < warmup:
            offset = model.personal_rate_offset(torch.cat(hidden),
                sum(len(item['target']) for item in support))
            losses = [F.cross_entropy(model.phones.logits(item['pool'] @ h, model.phones.prior),
                item['target'] - 1, weight=weights) + 2 * quantity_loss(model.rate(h, offset), item)
                for item, h in zip(support, hidden)]
        else:
            personal, offset = support_readout(model, support, hidden)
            losses = []
            for item in queries:
                h = model.phones.encode(motion_features(item['raw'], stats)[None])[0]
                rate = model.rate(h, offset)
                # Source recordings have audio-aligned phone intervals. Using
                # a still-inaccurate firing clock here associates identities
                # with the wrong motion and harms even held-out true intervals.
                pooled = item['pool'] @ h
                identity = F.cross_entropy(model.phones.logits(pooled, personal),
                                          item['target'] - 1, weight=weights)
                losses.append(identity + 2 * quantity_loss(rate, item))
        loss = torch.stack(losses).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if step == 0 or (step+1) % 100 == 0 or step+1 == warmup+episodes:
            row = dict(step=step+1, loss=float(loss.detach()), seconds=time.perf_counter()-started)
            print(json.dumps(row), flush=True)
            trace.append(row)
    torch.save(dict(config=asdict(model.config), model=model.state_dict(), class_weights=weights,
        symbols=symbols('ipa')[1:], source_ids=[x['id'] for x in items],
        budget_seconds=budget_seconds), out/'checkpoint.pt')
    write_jsonl(out/'trace.jsonl', trace)
    return dict(recordings=len(items), speakers=people, seconds=time.perf_counter()-started)


def load_model(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = LocalPhoneEvents(LocalConfig(**state['config']))
    model.load_state_dict(state['model'])
    return state, model.eval()


def adapt(prepared, checkpoint, output):
    started = time.perf_counter()
    items = load_readings(prepared)
    state, model = load_model(checkpoint)
    stats = statistics(items)
    with torch.no_grad():
        hidden = encode_readings(model, items, stats)
        personal, offset = support_readout(model, items, hidden)
    state.update(personal_weight=personal, rate_offset=offset, stats=stats,
        reading_ids=[x['id'] for x in items], reading_seconds=sum(x['seconds']+1 for x in items),
        adaptation_seconds=time.perf_counter()-started)
    torch.save(state, output)
    return dict(recordings=len(items), reading_seconds=state['reading_seconds'],
                adaptation_seconds=state['adaptation_seconds'])


def _refine_model(model, items, stats, personal, offset, epochs, learning_rate, rng):
    model.train()
    with torch.no_grad():
        model.phones.prior.copy_(personal)
    offset = nn.Parameter(offset.clone())
    target = torch.cat([item['target'] - 1 for item in items])
    counts = torch.bincount(target, minlength=model.config.classes).float()
    weights = (counts.sum()+len(counts)) / (len(counts)*(counts+1))
    parameters = [*model.parameters(), offset]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1e-4)
    trace = []
    for epoch in range(epochs):
        losses = []
        for index in rng.permutation(len(items)):
            item = items[int(index)]
            h = model.phones.encode(motion_features(item['raw'], stats)[None])[0]
            identity = F.cross_entropy(model.phones.logits(item['pool'] @ h, model.phones.prior),
                                      item['target'] - 1, weight=weights)
            loss = identity + 2 * quantity_loss(model.rate(h, offset), item)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 5.)
            optimizer.step()
            losses.append(float(loss.detach()))
        trace.append(dict(epoch=epoch+1, loss=float(np.mean(losses))))
    model.eval()
    with torch.no_grad():
        hidden = encode_readings(model, items, stats)
        offset = model.personal_rate_offset(torch.cat(hidden), len(target))
    return offset, trace


def refine(prepared, checkpoint, output, epochs=20, learning_rate=.0003, seed=6143):
    started = time.perf_counter()
    seed_all(seed)
    items = load_readings(prepared)
    state, model = load_model(checkpoint)
    offset, trace = _refine_model(model, items, state['stats'], state['personal_weight'],
        state['rate_offset'], epochs, learning_rate, np.random.default_rng(seed))
    for row in trace:
        if row['epoch'] == 1 or row['epoch'] % 10 == 0 or row['epoch'] == epochs:
            print(json.dumps(row), flush=True)
    state.update(model=model.state_dict(), personal_weight=model.phones.prior.detach(),
                 rate_offset=offset, refinement_epochs=epochs,
                 refinement_seconds=time.perf_counter()-started)
    torch.save(state, output)
    return dict(recordings=len(items), reading_seconds=state['reading_seconds'], epochs=epochs,
                refinement_seconds=state['refinement_seconds'])


def meta_refine(prepared, checkpoint, output, tasks=60, personal_epochs=20,
                personal_learning_rate=.0003, learning_rate=.0001,
                budget_seconds=180., seed=7391):
    """First-order MAML through the same complete personal update used in refine."""
    started = time.perf_counter()
    seed_all(seed)
    rng = np.random.default_rng(seed)
    items = load_readings(prepared)
    people = sorted({x['speaker'] for x in items})
    groups = {p: [x for x in items if x['speaker'] == p] for p in people}
    state, model = load_model(checkpoint)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    trace = []
    for task in range(tasks):
        own = groups[people[int(rng.integers(len(people)))]]
        order = rng.permutation(len(own))
        queries = [own[int(i)] for i in order[:2]]
        support, seconds = [], 0.
        for index in order[2:]:
            item = own[int(index)]
            if seconds + item['seconds'] + 1 <= budget_seconds:
                support.append(item)
                seconds += item['seconds'] + 1
        stats = statistics(support)
        personal = deepcopy(model)
        with torch.no_grad():
            hidden = encode_readings(personal, support, stats)
            initial, offset = support_readout(personal, support, hidden)
        offset, _ = _refine_model(personal, support, stats, initial, offset,
            personal_epochs, personal_learning_rate, rng)
        personal.zero_grad(set_to_none=True)
        losses = []
        for item in queries:
            h = personal.phones.encode(motion_features(item['raw'], stats)[None])[0]
            identity = F.cross_entropy(personal.phones.logits(item['pool'] @ h,
                personal.phones.prior), item['target']-1, weight=state['class_weights'])
            losses.append(identity + 2 * quantity_loss(personal.rate(h, offset), item))
        loss = torch.stack(losses).mean()
        loss.backward()
        optimizer.zero_grad(set_to_none=True)
        # First-order MAML uses held-out-query gradients at adapted weights,
        # without retaining hundreds of inner optimization graphs. Support and
        # query recordings are disjoint; this is not a support-loss update.
        for base, adapted in zip(model.parameters(), personal.parameters()):
            base.grad = None if adapted.grad is None else adapted.grad.detach().clone()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if task == 0 or (task+1) % 10 == 0 or task+1 == tasks:
            row = dict(task=task+1, loss=float(loss.detach()),
                support_seconds=seconds, seconds=time.perf_counter()-started)
            trace.append(row)
            print(json.dumps(row), flush=True)
    state.update(model=model.state_dict(), meta_refinement_tasks=tasks,
        meta_personal_epochs=personal_epochs, meta_personal_learning_rate=personal_learning_rate,
        budget_seconds=budget_seconds)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(state, out/'checkpoint.pt')
    write_jsonl(out/'trace.jsonl', trace)
    return dict(tasks=tasks, recordings=len(items), seconds=time.perf_counter()-started)


@torch.no_grad()
def predict(manifest, checkpoint, output):
    state, model = load_model(checkpoint)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    predictions = []
    for row in read_jsonl(manifest):
        raw, times = load_motion(row['features'])
        h = model.phones.encode(motion_features(torch.from_numpy(raw), state['stats'])[None])[0]
        rate = model.rate(h, state['rate_offset'])
        pooled, assignment = integrate(h, rate)
        probability = model.phones.logits(pooled, state['personal_weight']).softmax(-1)
        event_times = (assignment @ torch.as_tensor(times, dtype=assignment.dtype)).numpy()
        filename = row['id'] + '.npz'
        np.savez_compressed(out/filename, probabilities=probability.numpy(),
            symbols=np.asarray(state['symbols']), event_times=event_times, rate=rate.numpy(),
            timestamps=times)
        events = [dict(time_seconds=float(timestamp), alternatives=[
            dict(ipa=state['symbols'][int(i)], probability=float(p[i]))
            for i in p.argsort(descending=True)[:6]])
            for timestamp, p in zip(event_times, probability)]
        predictions.append(dict(id=row['id'], tokens=[state['symbols'][i] for i in
            probability.argmax(-1)], posterior=filename, events=events))
    write_jsonl(out/'predictions.jsonl', predictions)
    return dict(records=len(predictions))


def evaluate(prediction_directory, references, output):
    texts = {row['id']: row['text'] for row in read_jsonl(references)}
    details = []
    for row in read_jsonl(Path(prediction_directory)/'predictions.jsonl'):
        target = text_tokens(texts[row['id']], 'ipa')
        edits = jiwer.process_words(' '.join(target), ' '.join(row['tokens']))
        details.append(dict(id=row['id'], reference_phones=len(target),
            predicted_phones=len(row['tokens']), substitutions=edits.substitutions,
            deletions=edits.deletions, insertions=edits.insertions))
    counts = {k: sum(x[k] for x in details) for k in
        ('reference_phones', 'predicted_phones', 'substitutions', 'deletions', 'insertions')}
    errors = counts['substitutions'] + counts['deletions'] + counts['insertions']
    report = dict(records=len(details), errors=errors,
        phone_error_rate=errors/counts['reference_phones'], **counts)
    save_json(output, dict(**report, rows=details))
    return report
