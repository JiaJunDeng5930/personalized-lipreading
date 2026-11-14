"""Exact path sums and candidate search for the duration-aware IPA graph."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from math import ceil, inf
from pathlib import Path
import unicodedata

import numpy as np
import torch


SCHEMA = 'lip3d.duration-ipa.v1'


def timeline(timestamps, start, end, max_step):
    """Return the global clock and the source frame at each boundary, or -1."""
    timestamps = np.asarray(timestamps, dtype=np.float64)
    if (timestamps.ndim != 1 or not np.isfinite(timestamps).all()
            or not np.isfinite([start, end, max_step]).all()
            or end <= start or max_step <= 0
            or np.any((timestamps < start) | (timestamps >= end))):
        raise ValueError('Expected finite frame timestamps in the half-open video interval')
    times, first = np.unique(timestamps, return_index=True)
    frames = dict(zip(times, first.tolist()))
    anchors = sorted({start, end, *frames})
    clock, source = [], []
    for left, right in zip(anchors, anchors[1:]):
        ratio = (right - left) / max_step
        steps = max(1, ceil(ratio - 8 * np.finfo(np.float64).eps * ratio))
        clock.extend(np.linspace(left, right, steps, endpoint=False))
        source.extend([frames.get(left, -1)] + [-1] * (steps - 1))
    return np.array([*clock, end]), np.array([*source, -1], dtype=np.int64)


def logsumexp(values, dim):
    maximum = values.detach().amax(dim=dim, keepdim=True)
    maximum = torch.where(maximum.isfinite(), maximum, 0.)
    total = (values - maximum).exp().sum(dim=dim)
    logged = total.clamp_min(torch.finfo(total.dtype).tiny).log() + maximum.squeeze(dim)
    return torch.where(total > 0, logged, -inf)


@dataclass(frozen=True)
class Acceptor:
    states: int
    edges: tuple
    accepting: tuple


def sequence_acceptor(references, size):
    """Determinize a union of references whose positions are sets of unit IDs."""
    references = tuple(dict.fromkeys(tuple(tuple(sorted(set(choice))) for choice in ref)
                                    for ref in references))
    if not references or any(not choice or choice[0] < 0 or choice[-1] >= size
                             for ref in references for choice in ref):
        raise ValueError('Reference contains an empty choice or unsupported IPA unit')
    subsets = [tuple((i, 0) for i in range(len(references)))]
    ids = {subsets[0]: 0}
    edges, accepting = [], []
    for source, subset in enumerate(subsets):
        choices = defaultdict(list)
        for reference, position in subset:
            ref = references[reference]
            if position < len(ref):
                for unit in ref[position]:
                    choices[unit].append((reference, position + 1))
        if any(position == len(references[ref]) for ref, position in subset):
            accepting.append(source)
        for unit, positions in choices.items():
            destination = tuple(positions)
            if destination not in ids:
                ids[destination] = len(subsets)
                subsets.append(destination)
            edges.append((source, unit, ids[destination]))
    return Acceptor(len(subsets), tuple(edges), tuple(accepting))


def rendered_acceptor(rendered, symbols):
    rendered = unicodedata.normalize('NFC', rendered)
    edges = tuple((i, unit, i + len(symbol)) for i in range(len(rendered))
                  for unit, symbol in enumerate(symbols) if rendered.startswith(symbol, i))
    return Acceptor(len(rendered) + 1, edges, (len(rendered),))


@dataclass(frozen=True)
class ScoreTables:
    skip: torch.Tensor
    start: torch.Tensor
    end: torch.Tensor
    hold: torch.Tensor
    duration: torch.Tensor
    tail: torch.Tensor


class DurationGraph:
    """Reconstruct the graph from scores without storing its expanded edges."""

    def __init__(self, clock, symbols, scores, duration_limit=.36, max_emissions=2):
        self.clock = np.asarray(clock, dtype=np.float64)
        self.symbols = tuple(symbols)
        self.scores = scores
        self.duration_limit = duration_limit
        self.max_emissions = max_emissions
        self.intervals = len(self.clock) - 1
        self.phases = scores.hold.shape[1] - 1
        size = len(self.symbols)
        if (self.clock.ndim != 1 or self.intervals < 1 or not np.isfinite(self.clock).all()
                or np.any(np.diff(self.clock) <= 0) or self.phases < 1
                or not np.isfinite(duration_limit) or duration_limit <= 0 or max_emissions < 1
                or not size or len(set(self.symbols)) != size
                or any(not isinstance(s, str) or not s or s != unicodedata.normalize('NFC', s)
                       for s in self.symbols)):
            raise ValueError('Invalid duration graph clock, inventory or configuration')
        shapes = ((self.intervals,), (self.intervals + 1, size), (self.intervals + 1, size),
                  (self.intervals, self.phases + 1, size), (self.phases + 1, size), (size,))
        if any(tuple(value.shape) != shape for value, shape in zip(vars(scores).values(), shapes)):
            raise ValueError('Inconsistent duration score table dimensions')

    def age_at(self, t, starts):
        old = self.duration_limit
        return np.concatenate(([old], np.minimum(self.clock[t] - self.clock[starts], old)))

    def path_weights(self, acceptor=None, chunk_size=None):
        scores = self.scores
        size = len(self.symbols)
        if acceptor is None:
            acceptor = Acceptor(1, tuple((0, u, 0) for u in range(size)), (0,))
        if not acceptor.edges:
            return (scores.skip.sum() if 0 in acceptor.accepting
                    else scores.skip.new_tensor(-inf))
        use_compiled = (chunk_size is None and scores.start.device.type == 'cpu'
                        and scores.start.dtype in (torch.float32, torch.float64))
        if use_compiled:
            from .duration_acceleration import accelerated, njit
            if njit is not None:
                return accelerated(self, acceptor)
        device = scores.start.device
        origins, units, destinations = torch.tensor(acceptor.edges, device=device).T
        accepting = torch.tensor(acceptor.accepting, device=device, dtype=torch.long)
        idle = scores.start.new_full((acceptor.states,), -inf)
        idle[0] = 0.
        open_paths = scores.start.new_full((1, len(units)), -inf)
        starts = np.empty(0, dtype=np.int64)
        knots = scores.duration[:, units]

        def finish(values):
            maxima = values.detach().new_full((acceptor.states,), -inf)
            maxima.scatter_reduce_(0, destinations, values.detach(), reduce='amax')
            maxima = torch.where(maxima.isfinite(), maxima, 0.)
            totals = maxima.new_zeros(maxima.shape)
            totals.scatter_add_(0, destinations, (values - maxima[destinations]).exp())
            weight = totals.clamp_min(torch.finfo(totals.dtype).tiny).log() + maxima
            return torch.where(totals > 0, weight, -inf)

        length = self.intervals + 1
        chunk_size = length if chunk_size is None else chunk_size
        if chunk_size < 1:
            raise ValueError('chunk_size must be positive')
        for block in range(0, length, chunk_size):
            for t in range(block, min(block + chunk_size, length)):
                ages = self.age_at(t, starts)
                positions = torch.as_tensor(ages / self.duration_limit * self.phases,
                                            dtype=knots.dtype, device=device)
                lower = positions.long().clamp(max=self.phases)
                upper = (lower + 1).clamp(max=self.phases)
                durations = torch.lerp(knots[lower], knots[upper], (positions - lower)[:, None])
                start = scores.start[t, units]
                end = scores.end[t, units]
                completed = logsumexp(open_paths + durations, dim=0) + end
                instant = start + end + knots[0]
                idles = [idle]
                for count in range(self.max_emissions):
                    closing = idles[-1][origins] + instant
                    if count == 0:
                        closing = logsumexp(torch.stack((closing, completed)), dim=0)
                    idles.append(finish(closing))
                all_idle = logsumexp(torch.stack(idles), dim=0)
                if t == self.intervals:
                    return logsumexp(all_idle[accepting], dim=0)
                idle = all_idle + scores.skip[t]
                opened = torch.cat((open_paths, (all_idle[origins] + start)[None]), dim=0)
                ages = np.append(ages, 0.)
                phases = np.minimum((ages / self.duration_limit * self.phases).astype(int),
                                    self.phases)
                next_starts = np.append(starts, t)
                delta = self.clock[t + 1] - self.clock[t]
                overflow = torch.as_tensor(np.maximum(0., (ages - self.duration_limit) + delta),
                                           dtype=knots.dtype, device=device)
                held = opened + scores.hold[t, phases][:, units] + overflow[:, None] * scores.tail[units]
                retired = int(np.searchsorted(self.clock[next_starts],
                                              self.clock[t + 1] - self.duration_limit, side='right'))
                old = logsumexp(held[:retired + 1], dim=0)
                open_paths = torch.cat((old[None], held[retired + 1:]), dim=0)
                starts = next_starts[retired:]
        raise AssertionError('Missing terminal time')

    def loss(self, reference):
        constrained = self.path_weights(reference)
        if not constrained.isfinite().item():
            raise ValueError('No legal duration path can emit the reference on this timeline')
        return self.path_weights() - constrained

    def save(self, path, normalizer=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp.npz')
        if normalizer is None:
            with torch.no_grad():
                normalizer = self.path_weights().item()
        np.savez_compressed(temporary, schema=SCHEMA, clock=self.clock, symbols=self.symbols,
                            duration_limit=self.duration_limit, max_emissions=self.max_emissions,
                            log_normalizer=normalizer,
                            **{key: value.detach().cpu().numpy() for key, value in vars(self.scores).items()})
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            if data['schema'].item() != SCHEMA:
                raise ValueError('Unsupported duration IPA graph version')
            scores = ScoreTables(*(torch.from_numpy(data[key]) for key in ScoreTables.__annotations__))
            return cls(data['clock'], data['symbols'].tolist(), scores,
                       data['duration_limit'].item(), data['max_emissions'].item())

    def emission_expectations(self):
        """Posterior expected counts of finishes, by time and unit."""
        with torch.inference_mode(False), torch.enable_grad():
            end = self.scores.end.detach().clone().requires_grad_(True)
            scores = replace(self.scores, end=end)
            graph = DurationGraph(self.clock, self.symbols, scores,
                                  self.duration_limit, self.max_emissions)
            normalizer = graph.path_weights()
            counts, = torch.autograd.grad(normalizer, end)
            return counts.detach().numpy(), normalizer.item()

    @torch.no_grad()
    def candidates(self, width=32, count=8):
        """Find complete sequences by beam search and rescore against all alignments."""
        if width < 1 or count < 1:
            raise ValueError('Beam width and candidate count must be positive')
        scores = {key: value.detach().cpu().numpy() for key, value in vars(self.scores).items()}
        counts, normalizer = self.emission_expectations()
        per_time = counts.sum(axis=-1)
        expected = per_time.cumsum()
        distribution = counts / np.maximum(per_time[:, None], 1.e-20)
        entropy = -(counts * np.log(np.maximum(distribution, 1.e-20))).sum() / max(expected[-1], 1.e-20)
        size = len(self.symbols)
        idle = {(): 0.}
        opened = {}

        def add(table, key, score):
            table[key] = float(np.logaddexp(table.get(key, -inf), score))

        def reward(length, t):
            # Complete individual sequences split the probability mass across
            # many phone identities. Use the graph's typical count to guide
            # search; the exported weights still come from the exact graph.
            return entropy * length - .5 * (length - expected[t]) ** 2 / max(2., .2 * expected[t])

        def prune(table, t, prefix=lambda item: item):
            return dict(sorted(table.items(), key=lambda item: item[1] + reward(len(prefix(item[0])), t),
                               reverse=True)[:width])

        def propose(prefixes, values, t, emitted):
            if not prefixes:
                return
            keys = list(prefixes)
            matrix = np.array(list(prefixes.values()))[:, None] + values
            flat = matrix.ravel()
            k = min(width, len(flat))
            guidance = np.array([reward(len(prefix) + emitted, t) for prefix in keys])
            guided = (matrix + guidance[:, None]).ravel()
            for index in np.argpartition(guided, -k)[-k:]:
                parent, unit = divmod(int(index), size)
                yield keys[parent], unit, float(flat[index])

        for t in range(self.intervals + 1):
            all_idle = dict(idle)
            positive = {}
            for (prefix, unit, start), weight in opened.items():
                age = (self.duration_limit if start is None else
                       min(self.duration_limit, self.clock[t] - self.clock[start]))
                position = age / self.duration_limit * self.phases
                lower = min(int(position), self.phases)
                upper = min(lower + 1, self.phases)
                duration = (scores['duration'][lower, unit] * (1. - position + lower)
                            + scores['duration'][upper, unit] * (position - lower))
                add(positive, prefix + (unit,), weight + scores['end'][t, unit] + duration)
            instant = scores['start'][t] + scores['end'][t] + scores['duration'][0]
            for step in range(self.max_emissions):
                finished = positive if step == 0 else {}
                for prefix, unit, weight in propose(idle, instant, t, emitted=1):
                    add(finished, prefix + (unit,), weight)
                idle = prune(finished, t)
                for prefix, weight in idle.items():
                    add(all_idle, prefix, weight)
            all_idle = prune(all_idle, t)
            if t == self.intervals:
                break
            idle = {prefix: weight + scores['skip'][t] for prefix, weight in all_idle.items()}
            delta = self.clock[t + 1] - self.clock[t]
            following = {}
            for (prefix, unit, start), weight in opened.items():
                age = (self.duration_limit if start is None else
                       min(self.duration_limit, self.clock[t] - self.clock[start]))
                phase = min(int(age / self.duration_limit * self.phases), self.phases)
                next_start = None if age + delta >= self.duration_limit else start
                tail = max(0., age - self.duration_limit + delta) * scores['tail'][unit]
                add(following, (prefix, unit, next_start), weight + scores['hold'][t, phase, unit] + tail)
            for prefix, unit, weight in propose(all_idle, scores['start'][t] + scores['hold'][t, 0], t, emitted=0):
                tail = max(0., delta - self.duration_limit) * scores['tail'][unit]
                start = None if delta >= self.duration_limit else t
                add(following, (prefix, unit, start), weight + tail)
            opened = prune(following, t, prefix=lambda state: state[0])
        candidates = []
        for prefix in list(all_idle)[:count]:
            reference = sequence_acceptor((tuple((unit,) for unit in prefix),), size)
            weight = self.path_weights(reference).item() - normalizer
            sequence = tuple(self.symbols[unit] for unit in prefix)
            candidates.append((sequence, weight))
        return sorted(candidates, key=lambda item: item[1] + reward(len(item[0]), self.intervals),
                      reverse=True), normalizer
