from collections import Counter
from itertools import product
from math import exp

import numpy as np
import pytest
import torch

from lip3d.ctc import collapse, emission_count_probabilities, log_softmax
from lip3d.ipa_syllable_search import SyllableInventory, search, sequence_log_probability


def test_ctc_emission_count_sums_alignments_with_repeats():
    logp = log_softmax([[0., 1., -1.], [2., 1., -1.], [0., .5, 1.35], [3.5, 2.5, 3.]])
    expected = np.zeros(len(logp) + 1)
    for alignment in product(range(3), repeat=len(logp)):
        expected[len(collapse(alignment))] += exp(sum(logp[t, token] for t, token in enumerate(alignment)))
    np.testing.assert_allclose(emission_count_probabilities(logp), expected, atol=1.e-14)


class ToyDecoder:
    def __init__(self):
        self.probabilities = torch.tensor(
            [[.1, .3, .4, .2], [.5, .1, .1, .3], [.6, .2, .1, .1], [.2, .1, .2, .5],
             [.1, .45, .4, .05]], dtype=torch.float64)

    def prepare_video(self, visual, visible):
        return None

    def step(self, tokens, position, memory, cache):
        return self.probabilities[tokens].log(), None

    def select_cache(self, cache, parents):
        return None

    def forward_prepared(self, tokens, video, token_valid):
        return self.probabilities[tokens].log()


def test_syllable_paths_and_flat_ipa_are_normalized_over_all_counts():
    inventory = SyllableInventory((('a',), ('b',), ('a', 'b'), ('a', 'a')))
    model = ToyDecoder()
    counts = np.array([.1, .15, .2, .35, .2])
    by_path = {}
    rendered = Counter()

    def enumerate_paths(path, remaining, probability):
        if not remaining:
            by_path[path] = probability
            rendered[inventory.render(path)] += probability
            return
        prefix_tail = path[-1] if path else inventory.bos
        possible = [(i, int(n)) for i, n in enumerate(inventory.lengths) if n <= remaining]
        normalizer = sum(float(model.probabilities[prefix_tail, i]) for i, _ in possible)
        for unit, length in possible:
            next_probability = float(model.probabilities[prefix_tail, unit]) / normalizer
            enumerate_paths((*path, unit), remaining - length, probability * next_probability)

    for count, total in enumerate(counts):
        enumerate_paths((), count, float(total))
    visual = torch.empty(4, 2)
    visible = torch.ones(4, dtype=torch.bool)
    assert sum(rendered.values()) == pytest.approx(1.)
    assert len(list(inventory.segmentations(('a', 'a')))) == 2
    found = search(model, visual, visible, inventory, counts, beam=128, top=128)
    assert {path: exp(value) for value, path in found} == pytest.approx(by_path)
    for ipa, mass in rendered.items():
        actual = sequence_log_probability(model, visual, visible, inventory, counts, ipa, batch_size=2)
        assert exp(actual) == pytest.approx(mass)
    assert sequence_log_probability(model, visual, visible, inventory, counts, ('c',)) == -float('inf')
