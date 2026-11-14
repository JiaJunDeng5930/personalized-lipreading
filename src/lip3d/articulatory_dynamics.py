"""Infer IPA drive from observed 3D motion under personally fitted AR dynamics.

The control-state separation follows the task-dynamic interpretation of speech
gestures (Saltzman and Munhall, 1989, doi:10.1207/s15326969eco0104_2).
The AR approximation operates in observed FLAME coordinates, not anatomical
tract variables. It does not learn a probability of the next phone.
"""
from pathlib import Path
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import read_jsonl, save_json, seed_all, write_jsonl
from .data import load_motion
from .local_phone_learning import statistics, motion_features
from . import local_phone_events as events


def mouth_state(path):
    with np.load(path, allow_pickle=False) as data:
        points = torch.from_numpy(data['points'])
        indices = data['landmark_indices'].tolist()
        times = data['timestamps']
    lookup = {index: points[:, i] for i, index in enumerate(indices)}
    pairs = [(13, 14), (61, 291), (78, 308), (0, 17), (0, 13), (14, 17),
             (81, 178), (82, 87), (311, 402), (312, 317), (152, 14)]
    distances = [torch.linalg.vector_norm(lookup[a] - lookup[b], dim=-1)
                 for a, b in pairs]
    protrusion = ((lookup[13] + lookup[14]) / 2 - (lookup[61] + lookup[291]) / 2)[:, 2]
    return torch.stack([*distances, protrusion], -1), times


def readings(prepared, geometry_root, source_subset=False):
    items = events.load_readings(prepared)
    if geometry_root is not None:
        root = Path(geometry_root)
        # This experiment uses the available, previously extracted geometry
        # subset. Return its actual count rather than claiming all source clips.
        if source_subset:
            items = [x for x in items if (root / (x['id'] + '.npz')).exists()]
        for item in items:
            item['raw'], _ = mouth_state(root / (item['id'] + '.npz'))
    return items


def observed_history(x, order):
    # KNOWN LIMITATION: the motion before a recording begins is unobserved;
    # the first observed pose supplies those initial history coordinates.
    return torch.cat([torch.cat([x[:1].expand(lag, -1), x[:-lag]])
                      for lag in range(1, order + 1)], -1) if order else x[:, :0]


def observations(item, stats, order):
    x = (item['raw'] - stats['mean']) / stats['std']
    return x, observed_history(x, order)


class ControlledDynamics(nn.Module):
    def __init__(self, order, initial, variance):
        super().__init__()
        self.order = order
        self.prior = nn.Parameter(initial)
        self.log_history_penalty = nn.Parameter(torch.tensor(math.log(100.)))
        self.log_phone_penalty = nn.Parameter(torch.tensor(math.log(20.)))
        self.register_buffer('variance', variance)

    def adapt(self, items, stats):
        pairs = [observations(item, stats, self.order) for item in items]
        observed = torch.cat([x for x, _ in pairs])
        design = torch.cat([torch.cat([past, item['occupancy']], -1)
                            for item, (_, past) in zip(items, pairs)])
        history_size = self.order * observed.shape[-1]
        penalty = torch.cat([self.log_history_penalty.exp().expand(history_size),
                             self.log_phone_penalty.exp().expand(43)])
        matrix = design.T @ design + torch.diag(penalty)
        right = design.T @ observed + penalty[:, None] * self.prior
        fitted = torch.linalg.solve(matrix, right)
        residual = observed - design @ fitted
        # This is a posterior noise estimate from the actual known readings,
        # with the base's equivalent sample mass retained for short calibration.
        mass = self.log_phone_penalty.exp()
        variance = (residual.square().sum(0) + mass * self.variance) / (len(observed) + mass)
        return fitted, variance

    def scores(self, x, past, fitted, variance):
        history_size = self.order * x.shape[-1]
        innovation = x - past @ fitted[:history_size]
        drive = fitted[history_size + 1:]
        # All phones share the same noise model and reference weight. Identical
        # drives therefore receive identical likelihoods for identical motion.
        return -.5 * ((innovation[:, None] - drive[None]).square() / variance).sum(-1)


def initial_fit(items, order):
    groups = {person: [x for x in items if x['speaker'] == person]
              for person in sorted({x['speaker'] for x in items})}
    dimension = items[0]['raw'].shape[-1]
    width = dimension * order + 43
    gram = torch.zeros(width, width)
    cross = torch.zeros(width, dimension)
    pairs = []
    for own in groups.values():
        stats = statistics(own)
        for item in own:
            x, past = observations(item, stats, order)
            design = torch.cat([past, item['occupancy']], -1)
            gram += design.T @ design
            cross += design.T @ x
            pairs.append((design, x))
    initial = torch.linalg.solve(gram + 10 * torch.eye(width), cross)
    total = sum(len(x) for _, x in pairs)
    variance = sum((x - design @ initial).square().sum(0) for design, x in pairs) / total
    return initial, variance


def train(prepared, output, tasks=200, history=2, budget_seconds=180.,
          learning_rate=.001, seed=9117, geometry_root=None):
    started = time.perf_counter()
    seed_all(seed)
    data = torch.load(prepared, weights_only=True)
    items = readings(prepared, geometry_root, source_subset=True)
    people = sorted({x['speaker'] for x in items})
    groups = {p: [x for x in items if x['speaker'] == p] for p in people}
    model = ControlledDynamics(history, *initial_fit(items, history))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    trace = []
    for task in range(tasks):
        own = groups[people[int(rng.integers(len(people)))]]
        order = rng.permutation(len(own))
        query = [own[int(i)] for i in order[:2]]
        support, seconds = [], 0.
        for i in order[2:]:
            item = own[int(i)]
            if seconds + item['seconds'] + 1 <= budget_seconds:
                support.append(item)
                seconds += item['seconds'] + 1
        stats = statistics(support)
        fitted, variance = model.adapt(support, stats)
        losses = []
        for item in query:
            x, past = observations(item, stats, history)
            score = item['pool'] @ model.scores(x, past, fitted, variance)
            target = item['target'] - 1
            counts = torch.bincount(target, minlength=42).float()
            weights = len(target) / (42 * (counts + 1))
            identity = F.cross_entropy(score, target, weight=weights)
            design = torch.cat([past, item['occupancy']], -1)
            forward = ((x - design @ fitted).square() / variance).mean()
            losses.append(identity + .05 * forward)
        loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if task == 0 or (task + 1) % 25 == 0:
            row = dict(task=task+1, loss=float(loss.detach()), support_seconds=seconds,
                       seconds=time.perf_counter()-started)
            trace.append(row)
            print(json.dumps(row), flush=True)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    state = dict(model=model.state_dict(), history=history, symbols=data['symbols'][1:],
                 source_ids=[x['id'] for x in items], budget_seconds=budget_seconds,
                 representation='intrinsic-mouth' if geometry_root is not None else 'flame')
    torch.save(state, out/'checkpoint.pt')
    write_jsonl(out/'trace.jsonl', trace)
    result = dict(recordings=len(items), tasks=tasks, history=history,
                  training_seconds=time.perf_counter()-started)
    save_json(out/'run.json', result)
    return result


def load_model(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = ControlledDynamics(state['history'], state['model']['prior'], state['model']['variance'])
    model.load_state_dict(state['model'])
    return state, model.eval()


@torch.no_grad()
def adapt(prepared, checkpoint, output, geometry_root=None):
    started = time.perf_counter()
    items = readings(prepared, geometry_root)
    state, model = load_model(checkpoint)
    stats = statistics(items)
    fitted, variance = model.adapt(items, stats)
    state.update(fitted=fitted, personal_variance=variance, stats=stats,
                 reading_ids=[x['id'] for x in items],
                 reading_seconds=sum(x['seconds'] + 1 for x in items),
                 adaptation_seconds=time.perf_counter()-started)
    torch.save(state, output)
    return dict(recordings=len(items), reading_seconds=state['reading_seconds'],
                adaptation_seconds=state['adaptation_seconds'])


@torch.no_grad()
def predict(manifest, checkpoint, event_checkpoint, output, geometry_root=None):
    state, model = load_model(checkpoint)
    event_state, event_model = events.load_model(event_checkpoint)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    predictions = []
    for row in read_jsonl(manifest):
        raw, times = load_motion(row['features'])
        raw = torch.from_numpy(raw)
        h = event_model.phones.encode(motion_features(raw, event_state['stats'])[None])[0]
        rate = event_model.rate(h, event_state['rate_offset'])
        _, assignment = events.integrate(h, rate)
        physical = mouth_state(Path(geometry_root)/(row['id']+'.npz'))[0] \
            if state['representation'] == 'intrinsic-mouth' else raw
        x, past = observations(dict(raw=physical), state['stats'], model.order)
        # Average evidence over an event: densely sampled adjacent tracking
        # residuals are correlated and are not independent repeated experiments.
        log_score = assignment @ model.scores(x, past, state['fitted'], state['personal_variance'])
        probability = log_score.softmax(-1)
        event_times = (assignment @ torch.tensor(times, dtype=assignment.dtype)).numpy()
        filename = row['id'] + '.npz'
        np.savez_compressed(out/filename, probabilities=probability.numpy(),
                            symbols=np.asarray(state['symbols']), event_times=event_times)
        predictions.append(dict(id=row['id'], posterior=filename,
            tokens=[state['symbols'][int(i)] for i in probability.argmax(-1)],
            events=[dict(time_seconds=float(t), alternatives=[
                dict(ipa=state['symbols'][int(i)], probability=float(p[i]))
                for i in p.argsort(descending=True)[:6]])
                for t, p in zip(event_times, probability)]))
    write_jsonl(out/'predictions.jsonl', predictions)
    return dict(recordings=len(predictions), event_checkpoint=str(event_checkpoint))


def evaluate(prediction_directory, references, output):
    return events.evaluate(prediction_directory, references, output)
