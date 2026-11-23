"""Short-context motion features learned for a closed-form personal readout."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import time

import jiwer
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import read_jsonl, save_json, seed_all, write_jsonl
from .ctc import collapse
from .data import load_motion
from .mandarin import pronunciation, pronunciation_tokens, symbols, text_tokens
from .mandarin_temporal import build_mandarin_model
from .model import TemporalBlock


def statistics(items):
    raw = torch.cat([item['raw'] for item in items])
    return dict(mean=raw.mean(0), std=raw.std(0, correction=0).clamp_min(1e-4))


def motion_features(raw, stats):
    x = (raw - stats['mean']) / stats['std']
    return torch.cat([x, torch.cat([torch.zeros_like(x[:1]), x[1:] - x[:-1]])], -1)


def prepare(manifest, teacher, output, alignment_penalty=4.0):
    """Known training text supplies alignment supervision, never query features."""
    started = time.perf_counter()
    state = torch.load(teacher, map_location='cpu', weights_only=True)
    if state['architecture'] == 'history-ctc':
        raise ValueError('Local phone alignment requires a frame-independent IPA teacher checkpoint')
    network = build_mandarin_model(state['architecture'], state['config'])
    network.load_state_dict(state['model'])
    network.eval()
    alphabet = symbols('ipa')
    lookup = {phone: i for i, phone in enumerate(alphabet)}
    items = []
    for row in read_jsonl(manifest):
        raw, timestamps = load_motion(row['features'])
        items.append(dict(id=row['id'], speaker=row['speaker'], raw=torch.from_numpy(raw),
                          target=torch.tensor([lookup[p] for p in text_tokens(row['text'], 'ipa')]),
                          seconds=float(row['duration_seconds']), row=row,
                          timestamps=torch.from_numpy(timestamps)))
    people = sorted({item['speaker'] for item in items})
    coordinates = {person: statistics([x for x in items if x['speaker'] == person])
                   for person in people}
    for item in items:
        x = motion_features(item['raw'], coordinates[item['speaker']])
        with torch.no_grad():
            logits = network(x[None], torch.tensor([len(x)]))[0]
        row = item.pop('row')
        if alignment_penalty and row.get('syllable_spans'):
            # Audio-aligned known readings guide label timing only in this
            # training-side alignment step; the deployed encoder sees no spans.
            penalty = torch.full_like(logits, -alignment_penalty)
            penalty[:, 0] = 0
            reading = pronunciation(row['text'])
            for span in row['syllable_spans']:
                a, b = span['char_start'], span['char_end']
                target = [lookup[p] for p in pronunciation_tokens(reading[a:b], 'ipa')]
                lo = int(torch.searchsorted(item['timestamps'], span['start'] - .12))
                hi = int(torch.searchsorted(item['timestamps'], span['end'] + .12))
                penalty[lo:hi, target] = 0
            logits = logits + penalty
        logp = logits.log_softmax(-1).detach().requires_grad_()
        loss = F.ctc_loss(logp[:, None], item['target'], torch.tensor([len(x)]),
                          torch.tensor([len(item['target'])]), reduction='sum')
        gradient, = torch.autograd.grad(loss, logp)
        # CTCLoss's log-emission gradient is p(frame) minus its reference-
        # conditioned occupancy. Reusing it avoids a second alignment algorithm.
        occupancy = (logp.detach().exp() - gradient).clamp_min(0)
        item['occupancy'] = occupancy / occupancy.sum(-1, keepdim=True)
        item.pop('timestamps')
    torch.save(dict(items=items, symbols=alphabet, teacher=str(teacher)), output)
    return dict(recordings=len(items), speakers=people, frames=sum(len(x['raw']) for x in items),
                seconds=time.perf_counter() - started)


@dataclass
class LocalConfig:
    input_dim: int = 106
    width: int = 64
    blocks: int = 2
    classes: int = 43
    inner_steps: int = 6


class LocalRidgePhones(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.project = nn.Sequential(nn.Linear(config.input_dim, config.width),
                                     nn.LayerNorm(config.width), nn.GELU())
        self.temporal = nn.ModuleList([
            TemporalBlock(config.width, d, 0.) for d in (1, 2, 4, 8)[:config.blocks]
        ])
        self.prior = nn.Parameter(torch.zeros(config.width + 1, config.classes))
        self.log_scale = nn.Parameter(torch.tensor(math.log(12.)))
        self.log_ridge = nn.Parameter(torch.tensor(math.log(.03)))

    @property
    def radius(self):
        return sum(block.conv.dilation[0] for block in self.temporal)

    def encode(self, x):
        mask = torch.ones(x.shape[:2], dtype=torch.bool)
        x = self.project(x)
        for block in self.temporal:
            x = block(x, mask)
        x = F.normalize(x, dim=-1)
        return torch.cat([x, torch.ones_like(x[..., :1])], -1)

    def fit(self, h, target, class_weights):
        weighted = target * class_weights
        row_weights = weighted.sum(-1)
        normalizer = row_weights.sum()
        gram = h.T @ (row_weights[:, None] * h) / normalizer
        residual = weighted - row_weights[:, None] * (h @ self.prior)
        rhs = h.T @ residual / normalizer
        penalty = self.log_ridge.exp() * torch.eye(h.shape[1])
        initial = self.prior + torch.linalg.solve(gram + penalty, rhs)
        # The softmax link needs a probabilistic fit after probability-space
        # regression. These same updates run inside source tasks and personal
        # adaptation, so the outer loss learns the actual deployed update.
        with torch.enable_grad():
            weight = initial if self.training else initial.detach().requires_grad_()
            for _ in range(self.config.inner_steps):
                loss = frame_loss(self.logits(h, weight), target, class_weights)
                loss = loss + self.log_ridge.exp() * (weight-initial).square().sum() / self.config.classes
                gradient, = torch.autograd.grad(loss, weight, create_graph=self.training)
                weight = weight - .01 * gradient
        return weight if self.training else weight.detach()

    def logits(self, h, weight):
        return self.log_scale.exp() * (h @ weight)


def initialize(checkpoint, blocks, inner_steps):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = LocalConfig(input_dim=state['config']['input_dim'],
                         width=state['config']['width'], blocks=blocks,
                         classes=len(state['symbols']), inner_steps=inner_steps)
    model = LocalRidgePhones(config)
    donor = {key: value for key, value in state['model'].items() if key in model.state_dict()}
    model.load_state_dict(donor, strict=False)
    return model


def class_weights(items, power):
    counts = torch.cat([item['occupancy'] for item in items]).sum(0)
    weights = torch.ones_like(counts)
    # Blank is an alignment event. Only the conditional phone distribution is
    # balanced; forcing blank to share a uniform phone prior creates insertions.
    weights[1:] = ((counts[1:].sum() + len(counts) - 1) /
                   ((len(counts) - 1) * (counts[1:] + 1))).pow(power)
    return weights


def sample_windows(items, stats, count, radius, rng):
    lengths = np.array([len(item['raw']) for item in items])
    offsets = np.r_[0, lengths.cumsum()]
    sample = rng.integers(offsets[-1], size=count)
    recordings = np.searchsorted(offsets[1:], sample, side='right')
    windows, labels = [], []
    for index in np.unique(recordings):
        item = items[int(index)]
        centers = torch.as_tensor(sample[recordings == index] - offsets[index])
        x = motion_features(item['raw'], stats)
        padded = F.pad(x.T, (radius, radius))
        view = padded.unfold(1, 2 * radius + 1, 1).permute(1, 2, 0)
        windows.append(view[centers])
        labels.append(item['occupancy'][centers])
    return torch.cat(windows), torch.cat(labels)


def frame_loss(logits, target, weights):
    target = target * weights
    return -(target * logits.log_softmax(-1)).sum() / target.sum()


def save_model(path, model, weights, **extra):
    torch.save(dict(config=asdict(model.config), model=model.state_dict(),
                    class_weights=weights, symbols=symbols('ipa'), **extra), path)


def train(prepared, initialize_from, output, episodes=800, warmup=300, blocks=3,
          support_frames=384, query_recordings=2, learning_rate=.0003,
          budget_seconds=180., balance=1., sequence_weight=1., inner_steps=6, seed=6143):
    started = time.perf_counter()
    seed_all(seed)
    rng = np.random.default_rng(seed)
    items = torch.load(prepared, map_location='cpu', weights_only=True)['items']
    people = sorted({item['speaker'] for item in items})
    groups = {person: [item for item in items if item['speaker'] == person] for person in people}
    model = initialize(initialize_from, blocks, inner_steps)
    weights = class_weights(items, balance)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    trace = []
    for step in range(warmup + episodes):
        person = people[int(rng.integers(len(people)))]
        own = groups[person]
        order = rng.permutation(len(own))
        queries = [own[int(i)] for i in order[:query_recordings]]
        support, seconds = [], 0.
        for index in order[query_recordings:]:
            item = own[int(index)]
            if seconds + item['seconds'] + 1 <= budget_seconds:
                support.append(item)
                seconds += item['seconds'] + 1
        stats = statistics(support)
        x, y = sample_windows(support, stats, support_frames, model.radius, rng)
        h = model.encode(x)[:, model.radius]
        optimizer.zero_grad(set_to_none=True)
        if step < warmup:
            loss = frame_loss(model.logits(h, model.prior), y, weights)
        else:
            personal = model.fit(h, y, weights)
            losses = []
            for item in queries:
                xq = motion_features(item['raw'], stats)
                logits = model.logits(model.encode(xq[None])[0], personal)
                local = frame_loss(logits, item['occupancy'], weights)
                sequence = F.ctc_loss(logits.log_softmax(-1)[:, None], item['target'],
                    torch.tensor([len(xq)]), torch.tensor([len(item['target'])]),
                    reduction='sum') / len(item['target'])
                losses.append(local + sequence_weight * sequence)
            loss = torch.stack(losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == warmup + episodes:
            row = dict(step=step+1, phase='warmup' if step < warmup else 'post-adaptation',
                       loss=float(loss.detach()), seconds=time.perf_counter()-started,
                       ridge=float(model.log_ridge.detach().exp()),
                       scale=float(model.log_scale.detach().exp()))
            print(json.dumps(row), flush=True)
            trace.append(row)
            save_model(out/'checkpoint.pt', model, weights, source_ids=[x['id'] for x in items],
                       budget_seconds=budget_seconds, balance=balance, completed_steps=step+1)
    write_jsonl(out/'trace.jsonl', trace)
    return dict(recordings=len(items), speakers=people, episodes=episodes, warmup=warmup,
                feature_frames=2*model.radius+1, training_seconds=time.perf_counter()-started)


def load_model(checkpoint):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = LocalRidgePhones(LocalConfig(**state['config']))
    model.load_state_dict(state['model'])
    return state, model.eval()


def adapt(prepared, checkpoint, output, steps=0):
    started = time.perf_counter()
    items = torch.load(prepared, map_location='cpu', weights_only=True)['items']
    state, model = load_model(checkpoint)
    stats = statistics(items)
    with torch.no_grad():
        representations = [model.encode(motion_features(item['raw'], stats)[None])[0] for item in items]
        initial = model.fit(torch.cat(representations), torch.cat([item['occupancy'] for item in items]),
                            state['class_weights'])
    weight = nn.Parameter(initial.clone())
    optimizer = torch.optim.LBFGS([weight], lr=1., max_iter=steps,
                                  line_search_fn='strong_wolfe')
    target_count = sum(len(item['target']) for item in items)
    scale = model.log_scale.detach().exp()

    def closure():
        optimizer.zero_grad()
        losses = [F.ctc_loss((scale * (h @ weight)).log_softmax(-1)[:, None], item['target'],
                    torch.tensor([len(h)]), torch.tensor([len(item['target'])]), reduction='sum')
                  for h, item in zip(representations, items)]
        loss = torch.stack(losses).sum() / target_count
        # A probability regression followed by softmax overpredicts blank in
        # the first experiment. Calibrate the readout under its actual sequence
        # objective, keeping the local encoder fixed and the ridge solution near.
        loss = loss + model.log_ridge.detach().exp() * (weight-initial).square().sum() / model.config.classes
        loss.backward()
        return loss

    if steps:
        optimizer.step(closure)
    state.update(personal_weight=weight.detach(), stats=stats, reading_ids=[item['id'] for item in items],
                 reading_seconds=sum(item['seconds']+1 for item in items),
                 adaptation_seconds=time.perf_counter()-started)
    torch.save(state, output)
    return dict(reading_seconds=state['reading_seconds'], recordings=len(items), steps=steps,
                adaptation_seconds=state['adaptation_seconds'])


@torch.no_grad()
def predict(manifest, checkpoint, output):
    state, model = load_model(checkpoint)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    predictions = []
    for row in read_jsonl(manifest):
        raw, times = load_motion(row['features'])
        x = motion_features(torch.from_numpy(raw), state['stats'])
        h = model.encode(x[None])[0]
        logp = model.logits(h, state['personal_weight']).log_softmax(-1).numpy()
        filename = row['id'] + '.npz'
        np.savez_compressed(out/filename, log_probs=logp, symbols=np.asarray(state['symbols']),
                            timestamps=times)
        phones = [state['symbols'][i] for i in collapse(logp.argmax(-1))]
        predictions.append(dict(id=row['id'], tokens=phones, posterior=filename))
    write_jsonl(out/'predictions.jsonl', predictions)
    return dict(records=len(predictions))


def evaluate(prediction_directory, references, output):
    root = Path(prediction_directory)
    texts = {row['id']: row['text'] for row in read_jsonl(references)}
    total_nll = errors = phones = frames = 0
    details = []
    for row in read_jsonl(root/'predictions.jsonl'):
        target = text_tokens(texts[row['id']], 'ipa')
        edits = jiwer.process_words(' '.join(target), ' '.join(row['tokens']))
        with np.load(root/row['posterior']) as data:
            logp = torch.from_numpy(data['log_probs']).double()
            alphabet = data['symbols'].tolist()
        y = torch.tensor([alphabet.index(p) for p in target])
        nll = float(F.ctc_loss(logp[:, None], y, torch.tensor([len(logp)]),
                               torch.tensor([len(y)]), reduction='sum'))
        count = edits.substitutions + edits.insertions + edits.deletions
        total_nll += nll
        errors += count
        phones += len(y)
        frames += len(logp)
        details.append(dict(id=row['id'], errors=count, reference_phones=len(y), nll=nll,
                            predicted_phones=len(row['tokens'])))
    report = dict(records=len(details), errors=errors, reference_phones=phones,
                  phone_error_rate=errors/phones, nll_per_phone=total_nll/phones,
                  frames=frames, rows=details)
    save_json(output, report)
    return {key:value for key,value in report.items() if key!='rows'}
