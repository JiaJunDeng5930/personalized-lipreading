"""Predict IPA using video-conditioned syllable embeddings and CTC alignment."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

from .ipa_syllable_decoder import DecoderCache, VisualDecoderLayers
from .syllable_ctc_prefix import SyllableCTCPrefix


def grouped_logits(logits, assignment, size):
    """Log-sum-exp over the components supporting each output."""
    indices = assignment.expand_as(logits)
    shape = (*logits.shape[:-1], size)
    maxima = logits.new_full(shape, -torch.inf)
    maxima.scatter_reduce_(-1, indices, logits.detach(), 'amax')
    mass = (logits - maxima.gather(-1, indices)).exp()
    return maxima + logits.new_zeros(shape).scatter_add(-1, indices, mass).log()


class PrefixState(NamedTuple):
    hidden: torch.Tensor
    cache: DecoderCache
    ctc: SyllableCTCPrefix
    position: int


class IPAComponentDecoder(VisualDecoderLayers):
    def __init__(self, parameters, components, frame_groups, heads=12):
        embeddings = parameters['component_embedding']
        super().__init__(parameters, embeddings.shape[1], heads)
        self.components = components
        self.frame_groups = frame_groups
        self.groups = int(components.max()) + 1
        self.eos = self.groups
        self.opening = self.groups + 1
        self.read_groups = torch.cat((components, components.new_tensor([self.eos, self.opening])))
        self.rows = tuple(torch.where(components == i)[0] for i in range(self.groups))
        if any(not len(rows) for rows in self.rows):
            raise ValueError('Every output syllable needs a component')

    def component_logits(self, hidden):
        return self._linear(self._norm(hidden, 'after_norm'), 'output_layer')

    def frames(self, visual):
        logits = self._linear(visual, 'frame_layer')
        return grouped_logits(logits, self.frame_groups, self.groups + 1).double().log_softmax(-1).cpu().numpy()

    def start(self, video, log_frames):
        begin, language, opening = self._parameters['initial_embedding']
        _, cache = self.step_embedding(begin[None], 0, video)
        hidden, cache = self.step_embedding(language[None], 1, video, cache)
        logits = grouped_logits(self.component_logits(hidden), self.read_groups, self.groups + 2)
        position = 2
        if logits[0, self.opening] > logits[0, :self.opening].max():
            hidden, cache = self.step_embedding(opening[None], position, video, cache)
            position += 1
        return PrefixState(hidden, cache, SyllableCTCPrefix(log_frames), position)

    def next(self, state, weight):
        logits = self.component_logits(state.hidden)
        attention = grouped_logits(logits, self.read_groups, self.groups + 2)[:, :self.opening]
        ctc, end = state.ctc.extensions()
        joint = (1. - weight) * attention.double().cpu().numpy() + weight * np.column_stack((ctc, end))
        return joint - np.logaddexp.reduce(joint, axis=1, keepdims=True), logits, ctc

    def advance(self, state, parents, symbols, logits, ctc, video):
        embeddings = []
        for parent, symbol in zip(parents, symbols, strict=True):
            rows = self.rows[symbol]
            posterior = logits[parent, rows].softmax(-1)
            embeddings.append(posterior @ self._parameters['component_embedding'][rows])
        parents_tensor = torch.as_tensor(parents, device=logits.device)
        cache = self.select_cache(state.cache, parents_tensor)
        hidden, cache = self.step_embedding(torch.stack(embeddings), state.position, video, cache)
        child = state.ctc.extend(parents, symbols, ctc[parents, symbols])
        return PrefixState(hidden, cache, child, state.position + 1)


class PronunciationDistribution:
    """One video's normalized syllable distribution and its induced flat IPA."""

    def __init__(self, decoder, inventory, hidden, visible, ctc_weight):
        if not 0. < ctc_weight < 1.:
            raise ValueError('The CTC contribution must be strictly between zero and one')
        self.decoder = decoder
        self.inventory = inventory
        self.weight = ctc_weight
        self.video = decoder.prepare_video(hidden, visible)
        self.start = decoder.start(self.video, decoder.frames(hidden))
        self.max_groups = len(hidden)

    def next_symbols(self, state):
        return self.decoder.next(state, self.weight)

    def advance(self, state, parents, symbols, logits, ctc):
        return self.decoder.advance(state, parents, symbols, logits, ctc, self.video)

    def search(self, beam, top):
        if min(beam, top) < 1:
            raise ValueError('Expected positive search sizes')
        state = self.start
        paths, scores, complete = [()], np.zeros(1), []
        for _ in range(self.max_groups + 1):
            conditional, logits, ctc = self.next_symbols(state)
            total = scores[:, None] + conditional
            complete.extend((float(value), path) for value, path in zip(total[:, -1], paths, strict=True)
                            if np.isfinite(value))
            complete = sorted(complete, reverse=True)[:top]
            live = total[:, :-1].ravel()
            chosen = np.argsort(-live, kind='stable')[:beam]
            chosen = chosen[np.isfinite(live[chosen])]
            if not len(chosen) or (len(complete) == top and complete[-1][0] >= live[chosen[0]]):
                break
            parents, symbols = np.divmod(chosen, self.decoder.groups)
            state = self.advance(state, parents, symbols, logits, ctc)
            paths = [(*paths[p], int(s)) for p, s in zip(parents, symbols, strict=True)]
            scores = live[chosen]
        return dict((path, logp) for logp, path in complete)

    def _path_scores(self, paths):
        state = self.start
        scores = np.zeros(len(paths))
        active = list(range(len(paths)))
        # At the root all target paths share the same decoder and CTC state.
        parents = np.zeros(len(paths), dtype=int)
        for position in range(max(map(len, paths)) + 1):
            conditional, logits, ctc = self.next_symbols(state)
            chosen = np.array([paths[i][position] if position < len(paths[i]) else self.decoder.eos
                               for i in active], dtype=int)
            scores[active] += conditional[parents, chosen]
            keep = (chosen != self.decoder.eos) & np.isfinite(scores[active])
            if not keep.any():
                break
            active = [i for i, retain in zip(active, keep, strict=True) if retain]
            branches, parents = np.unique(np.column_stack((parents[keep], chosen[keep])),
                                          axis=0, return_inverse=True)
            parents = parents.reshape(-1)
            state = self.advance(state, branches[:, 0], branches[:, 1], logits, ctc)
        return scores

    def _sequence_scores(self, strings, known_paths, batch_size):
        if batch_size < 1:
            raise ValueError('Expected a positive segmentation batch size')
        scores = np.full(len(strings), -np.inf)
        pending, owners = [], []

        def flush():
            np.logaddexp.at(scores, owners, self._path_scores(pending))
            pending.clear()
            owners.clear()

        for i, units in enumerate(strings):
            for path in self.inventory.segmentations(units):
                if len(path) > self.max_groups:
                    continue
                if path in known_paths:
                    scores[i] = np.logaddexp(scores[i], known_paths[path])
                else:
                    pending.append(path)
                    owners.append(i)
                    if len(pending) == batch_size:
                        flush()
        if pending:
            flush()
        return scores

    def sequence_log_probability(self, units, known_paths=None, batch_size=4):
        scores = self._sequence_scores([units], {} if known_paths is None else known_paths, batch_size)
        return float(scores[0])

    def candidates(self, beam, top):
        complete = self.search(beam, top)
        strings = sorted({self.inventory.render(path) for path in complete})
        scores = self._sequence_scores(strings, complete, batch_size=4)
        return [dict(ipa=list(ipa), log_probability=float(score))
                for score, ipa in sorted(zip(scores, strings, strict=True), reverse=True)]


class PairedPronunciationDistribution(PronunciationDistribution):
    """Pool two distributions at each IPA prefix of the same recording."""

    def __init__(self, first, second, second_weight=.5):
        if first.inventory.groups != second.inventory.groups:
            raise ValueError('Both views require the same IPA syllable inventory')
        weight = np.asarray(second_weight)
        if (weight.shape not in ((), (len(first.inventory.groups) + 1,))
                or not np.all((weight > 0.) & (weight < 1.))):
            raise ValueError('Both visual distributions require positive weight')
        self.views = (first, second)
        self.second_weight = weight.item() if weight.ndim == 0 else weight
        self.decoder, self.inventory = first.decoder, first.inventory
        self.start = (first.start, second.start)
        self.max_groups = min(first.max_groups, second.max_groups)

    @classmethod
    def from_calibration_counts(cls, shared, personal, counts):
        counts = np.asarray(counts)
        if (counts.shape != (len(personal.inventory.groups),) or counts.dtype.kind not in 'iu'
                or np.any(counts < 0)):
            raise ValueError('Expected one nonnegative calibration count per IPA syllable')
        # Every complete reading teaches the stop decision. The measured recipe
        # gives it near-unit personal weight, independently of the next syllable.
        support = np.append(counts.astype(np.float64), 10000.)
        return cls(shared, personal, .30 + .70 * support / (support + 1.))

    def next_symbols(self, state):
        (left, x, a), (right, y, b) = [view.next_symbols(s) for view, s in zip(self.views, state, strict=True)]
        pooled = (1. - self.second_weight) * left + self.second_weight * right
        return pooled - np.logaddexp.reduce(pooled, axis=1, keepdims=True), (x, y), (a, b)

    def advance(self, state, parents, symbols, logits, ctc):
        return tuple(view.advance(s, parents, symbols, l, c)
                     for view, s, l, c in zip(self.views, state, logits, ctc, strict=True))
