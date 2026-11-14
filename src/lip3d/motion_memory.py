"""Episodically learned motion similarity with personal multi-example IPA memory.

Matching Networks (Vinyals et al., 2016, arXiv:1606.04080) motivate the
support/query objective. Here the readout averages kernels within each IPA
class, and CIF separately estimates when to emit a phone from local motion.
"""
from dataclasses import asdict
from pathlib import Path
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import read_jsonl, seed_all, write_jsonl
from .data import load_motion
from .local_phone_learning import LocalConfig, motion_features, statistics
from .local_phone_events import (LocalPhoneEvents, encode_readings, integrate,
                                 load_readings, quantity_loss, evaluate)
from .mandarin import symbols


class MotionMemory(nn.Module):
    def __init__(self, config, anchors_per_phone=4):
        super().__init__()
        self.config = config
        self.network = LocalPhoneEvents(config)
        self.anchors = nn.Parameter(torch.randn(config.classes, anchors_per_phone, config.width))
        self.log_concentration = nn.Parameter(torch.tensor(math.log(20.)))
        self.log_anchor_mass = nn.Parameter(torch.zeros(()))
        for name in ('prior', 'log_scale', 'log_ridge'):
            getattr(self.network.phones, name).requires_grad_(False)

    def vectors(self, pooled):
        return F.normalize(pooled[..., :self.config.width], dim=-1)

    def log_probabilities(self, pooled, memory, labels):
        query = self.vectors(pooled)
        concentration = self.log_concentration.exp()
        similarities = concentration * query @ memory.T
        anchors = F.normalize(self.anchors, dim=-1)
        generic = concentration * torch.einsum('qd,ckd->qck', query, anchors)
        generic = generic + self.log_anchor_mass - math.log(anchors.shape[1])
        counts = torch.bincount(labels, minlength=self.config.classes)
        # Averaging each class's kernels estimates conditional motion density.
        # The number of times a phone appeared in the reading is not its prior.
        scores = torch.stack([torch.logsumexp(torch.cat([
            similarities[:, labels == phone], generic[:, phone]], dim=-1), dim=-1)
            for phone in range(self.config.classes)], dim=-1)
        scores = scores - (counts + self.log_anchor_mass.exp()).log()
        return scores.log_softmax(-1)


def make_memory(model, items, hidden):
    pooled = torch.cat([item['pool'] @ h for item, h in zip(items, hidden)])
    labels = torch.cat([item['target'] - 1 for item in items])
    return model.vectors(pooled), labels


def initialize(checkpoint, items, seed):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = MotionMemory(LocalConfig(**state['config']))
    model.network.load_state_dict(state['model'])
    rng = np.random.default_rng(seed)
    by_person = {p: [x for x in items if x['speaker'] == p]
                 for p in sorted({x['speaker'] for x in items})}
    all_vectors, all_labels = [], []
    with torch.no_grad():
        for own in by_person.values():
            hidden = encode_readings(model.network, own, statistics(own))
            vectors, labels = make_memory(model, own, hidden)
            all_vectors.append(vectors)
            all_labels.append(labels)
        vectors, labels = torch.cat(all_vectors), torch.cat(all_labels)
        for phone in range(model.config.classes):
            own = vectors[labels == phone]
            indices = rng.choice(len(own), model.anchors.shape[1], replace=True)
            model.anchors[phone].copy_(own[indices])
    return model


def train(prepared, initialize_from, output, episodes=600, learning_rate=.0003,
          budget_seconds=180., seed=9071):
    started = time.perf_counter()
    seed_all(seed)
    rng = np.random.default_rng(seed)
    items = load_readings(prepared)
    people = sorted({x['speaker'] for x in items})
    groups = {p: [x for x in items if x['speaker'] == p] for p in people}
    model = initialize(initialize_from, items, seed)
    counts = torch.bincount(torch.cat([x['target'] - 1 for x in items]),
                            minlength=model.config.classes).float()
    class_weights = counts.sum() / (len(counts) * counts)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=learning_rate, weight_decay=1e-4)
    trace = []
    for step in range(episodes):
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
        hidden = encode_readings(model.network, support, stats)
        memory, labels = make_memory(model, support, hidden)
        offset = model.network.personal_rate_offset(torch.cat(hidden), len(labels))
        losses = []
        for item in queries:
            h = model.network.phones.encode(motion_features(item['raw'], stats)[None])[0]
            rate = model.network.rate(h, offset)
            # Early CIF timing can drift even when its total count is right.
            # Known training audio gives the identity task physical intervals;
            # otherwise a wrong interval is taught to resemble the wrong IPA.
            pooled = item['pool'] @ h
            logp = model.log_probabilities(pooled, memory, labels)
            losses.append(F.nll_loss(logp, item['target']-1, weight=class_weights)
                          + 2 * quantity_loss(rate, item))
        optimizer.zero_grad(set_to_none=True)
        loss = torch.stack(losses).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if step == 0 or (step+1) % 100 == 0 or step+1 == episodes:
            row = dict(step=step+1, loss=float(loss.detach()),
                concentration=float(model.log_concentration.detach().exp()),
                anchor_mass=float(model.log_anchor_mass.detach().exp()),
                seconds=time.perf_counter()-started)
            trace.append(row)
            print(json.dumps(row), flush=True)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(config=asdict(model.config), model=model.state_dict(),
        anchors_per_phone=model.anchors.shape[1], symbols=symbols('ipa')[1:],
        source_ids=[x['id'] for x in items], budget_seconds=budget_seconds,
        identity_supervision='known-reading audio intervals'), out/'checkpoint.pt')
    write_jsonl(out/'trace.jsonl', trace)
    return dict(recordings=len(items), episodes=episodes, training_seconds=time.perf_counter()-started)


def load_model(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = MotionMemory(LocalConfig(**state['config']), state['anchors_per_phone'])
    model.load_state_dict(state['model'])
    return state, model.eval()


def adapt(prepared, checkpoint, output, steps=0, learning_rate=.001):
    started = time.perf_counter()
    items = load_readings(prepared)
    state, model = load_model(checkpoint)
    stats = statistics(items)
    counts = torch.bincount(torch.cat([x['target']-1 for x in items]),
                            minlength=model.config.classes).float()
    weights = (counts.sum()+len(counts)) / (len(counts)*(counts+1))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=learning_rate, weight_decay=1e-4)
    rng = np.random.default_rng(3181)
    for _ in range(steps):
        order = rng.permutation(len(items))
        query = items[int(order[0])]
        support = [items[int(i)] for i in order[1:7]]
        hidden = encode_readings(model.network, support, stats)
        memory, labels = make_memory(model, support, hidden)
        h = model.network.phones.encode(motion_features(query['raw'], stats)[None])[0]
        logp = model.log_probabilities(query['pool'] @ h, memory, labels)
        loss = F.nll_loss(logp, query['target']-1, weight=weights)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
    with torch.no_grad():
        hidden = encode_readings(model.network, items, stats)
        memory, labels = make_memory(model, items, hidden)
        offset = model.network.personal_rate_offset(torch.cat(hidden), len(labels))
    state['model'] = model.state_dict()
    state.update(memory=memory, labels=labels, rate_offset=offset, stats=stats,
        reading_ids=[x['id'] for x in items], reading_seconds=sum(x['seconds']+1 for x in items),
        adaptation_seconds=time.perf_counter()-started, adaptation_steps=steps)
    torch.save(state, output)
    return dict(recordings=len(items), memory_examples=len(labels),
        reading_seconds=state['reading_seconds'], adaptation_seconds=state['adaptation_seconds'])


@torch.no_grad()
def predict(manifest, checkpoint, output):
    state, model = load_model(checkpoint)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    predictions = []
    for row in read_jsonl(manifest):
        raw, times = load_motion(row['features'])
        h = model.network.phones.encode(motion_features(torch.from_numpy(raw), state['stats'])[None])[0]
        rate = model.network.rate(h, state['rate_offset'])
        pooled, assignment = integrate(h, rate)
        probability = model.log_probabilities(pooled, state['memory'], state['labels']).exp()
        event_times = (assignment @ torch.as_tensor(times, dtype=assignment.dtype)).numpy()
        filename = row['id'] + '.npz'
        np.savez_compressed(out/filename, probabilities=probability.numpy(),
            symbols=np.asarray(state['symbols']), event_times=event_times,
            rate=rate.numpy(), timestamps=times)
        events = [dict(time_seconds=float(timestamp), alternatives=[
            dict(ipa=state['symbols'][int(i)], probability=float(p[i]))
            for i in p.argsort(descending=True)[:6]])
            for timestamp, p in zip(event_times, probability)]
        predictions.append(dict(id=row['id'], tokens=[state['symbols'][i] for i in
            probability.argmax(-1)], posterior=filename, events=events))
    write_jsonl(out/'predictions.jsonl', predictions)
    return dict(records=len(predictions))
