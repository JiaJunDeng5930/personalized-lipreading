"""Normalized IPA generation with a visual CTC count and learned syllable identities."""

from __future__ import annotations

from collections import defaultdict
from itertools import islice
from math import log

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence


class SyllableInventory:
    def __init__(self, groups):
        if not isinstance(groups, (list, tuple)) or any(
                not isinstance(group, (list, tuple)) or not group
                or any(not isinstance(phone, str) or not phone for phone in group)
                for group in groups):
            raise ValueError('Expected a sequence of IPA tuples')
        self.groups = tuple(tuple(group) for group in groups)
        self.ids = {syllable: i for i, syllable in enumerate(self.groups)}
        if not self.groups or len(self.ids) != len(self.groups):
            raise ValueError('Expected distinct nonempty IPA syllables')
        self.lengths = np.array([len(group) for group in self.groups])
        if not (self.lengths == 1).any():
            raise ValueError('The inventory must support at least one single-phone syllable')
        self.bos = len(self.groups)
        self.starts = defaultdict(list)
        for index, syllable in enumerate(self.groups):
            self.starts[syllable[0]].append((syllable, index))

    def render(self, sequence):
        return tuple(phone for token in sequence for phone in self.groups[token])

    def segmentations(self, ipa):
        """Enumerate every complete syllabification, with no duplicate paths."""
        ipa = tuple(ipa)
        ends = [[] for _ in ipa] + [[(len(ipa), None)]]
        for start in range(len(ipa) - 1, -1, -1):
            ends[start] = []
            for syllable, index in self.starts.get(ipa[start], ()):
                stop = start + len(syllable)
                if ipa[start:stop] == syllable and ends[stop]:
                    ends[start].append((stop, index))

        pending = [(0, ())]
        while pending:
            start, path = pending.pop()
            if start == len(ipa):
                yield path
            else:
                pending.extend((stop, (*path, index)) for stop, index in reversed(ends[start]))


def count_extensions(joint, emitted, logp, lengths):
    """Score ending and continuing with each next syllable at each prefix."""
    maximum = joint.shape[1] - 1
    remaining = np.arange(maximum + 1)[None, :] - emitted[:, None]
    adjusted = joint.copy()
    # For every stored count the next syllable distribution is conditional
    # on fitting its remaining phones. Long counts allow every syllable.
    for right in range(1, int(lengths.max())):
        normalizer = np.logaddexp.reduce(logp[:, lengths <= right], axis=1)
        adjusted -= np.where(remaining == right, normalizer[:, None], 0.)
    child_count = emitted[:, None] + lengths[None, :]
    rows = np.arange(len(emitted))[:, None]
    finished = adjusted[rows, child_count.clip(0, maximum)] + logp
    finished = np.where(child_count <= maximum, finished, -np.inf)
    tail = np.logaddexp.accumulate(adjusted[:, ::-1], axis=1)[:, ::-1]
    running = tail[rows, (child_count + 1).clip(0, maximum)] + logp
    return adjusted, child_count, finished, np.where(child_count < maximum, running, -np.inf)


@torch.inference_mode()
def search(decoder, visual, visible, inventory, counts, beam, top):
    """Propose grouped candidates and keep their probabilities in the full model."""
    if beam < 1 or top < 1:
        raise ValueError('Expected positive IPA beam and candidate sizes')
    count_logp = np.full(len(counts), -np.inf)
    np.log(counts, out=count_logp, where=counts > 0.)
    complete = [(float(count_logp[0]), ())] if counts[0] > 0. else []
    count_logp[0] = -np.inf
    joint = count_logp[None]
    if not np.isfinite(joint).any():
        return complete
    lengths = inventory.lengths
    memory = decoder.prepare_video(visual, visible)
    emitted = np.array([0])
    paths = [()]
    newest = torch.tensor([inventory.bos], device=visual.device)
    cache = None
    for index in range(len(counts) - 1):
        logits, cache = decoder.step(newest, index, memory, cache)
        logp = logits.double().log_softmax(dim=-1).cpu().numpy()
        adjusted, child_count, end, running = count_extensions(joint, emitted, logp, lengths)

        flat = end.ravel()
        finished = np.argsort(-flat, kind='stable')[:top]
        for option in finished[np.isfinite(flat[finished])]:
            parent, symbol = divmod(int(option), len(lengths))
            complete.append((float(flat[option]), (*paths[parent], symbol)))
        complete = sorted(complete, reverse=True)[:top]

        flat = running.ravel()
        chosen = np.argsort(-flat, kind='stable')[:beam]
        chosen = chosen[np.isfinite(flat[chosen])]
        if not len(chosen) or (len(complete) == top and complete[-1][0] >= flat[chosen[0]]):
            break
        parents, symbols = np.divmod(chosen, len(lengths))
        emitted = child_count[parents, symbols]
        selected = adjusted[parents] + logp[parents, symbols, None]
        joint = np.where(np.arange(len(counts))[None, :] > emitted[:, None], selected, -np.inf)
        paths = [(*paths[parent], int(symbol)) for parent, symbol in zip(parents, symbols, strict=True)]
        newest = torch.as_tensor(symbols, device=visual.device)
        cache = decoder.select_cache(cache, torch.as_tensor(parents, device=visual.device))
    return complete


def conditional_logits(logits, remaining, inventory):
    lengths = torch.as_tensor(inventory.lengths, device=logits.device)
    return logits.masked_fill(lengths > remaining[..., None], -torch.inf).log_softmax(dim=-1)


@torch.inference_mode()
def sequence_log_probability(decoder, visual, visible, inventory, counts, sequence, batch_size=4):
    """Sum every path that renders the requested flat IPA sequence."""
    if batch_size < 1:
        raise ValueError('Expected a positive segmentation batch size')
    sequence = tuple(sequence)
    length = len(sequence)
    if length >= len(counts) or counts[length] == 0:
        return -float('inf')
    log_count = log(float(counts[length]))
    if not length:
        return log_count
    alternatives = inventory.segmentations(sequence)
    device = visual.device
    video = decoder.prepare_video(visual, visible)
    total = -np.inf
    while paths := list(islice(alternatives, batch_size)):
        choices = [torch.tensor(path, device=device) for path in paths]
        histories = [torch.cat((target.new_tensor([inventory.bos]), target[:-1])) for target in choices]
        preceding = pad_sequence(histories, batch_first=True, padding_value=inventory.bos)
        targets = pad_sequence(choices, batch_first=True, padding_value=0)
        lengths = torch.as_tensor(inventory.lengths, device=device)
        remaining = pad_sequence([lengths[target].flip((0,)).cumsum(0).flip((0,)) for target in choices],
                                 batch_first=True, padding_value=1)
        valid = torch.arange(preceding.shape[1], device=device)[None, :] < preceding.new_tensor(
            [len(path) for path in paths])[:, None]
        logits = decoder.forward_prepared(preceding, video, token_valid=valid)
        logp = conditional_logits(logits.double(), remaining, inventory)
        selected = logp.gather(-1, targets[..., None]).squeeze(-1).masked_fill(~valid, 0.)
        total = np.logaddexp(total, float(selected.sum(-1).logsumexp(0)))
    return log_count + float(total)
