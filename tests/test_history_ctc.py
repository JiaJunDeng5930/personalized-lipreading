import itertools
import unittest

import numpy as np
import torch

from lip3d.ctc import collapse, ctc_sequence_logprobs
from lip3d.history_ctc import HistoryCTC


def enumerate_paths(distribution):
    frames, symbols = distribution.base.shape
    totals = {}
    for path in itertools.product(range(symbols), repeat=frames):
        weight = 1.
        raw = history = 0
        for time, actual in enumerate(path):
            if actual == 0 or actual == raw:
                score = distribution.base[time, actual]
            else:
                row = distribution.after_phone if raw else distribution.after_blank
                score = row[time, history, actual - 1]
                history = actual
            weight *= float(score.detach().exp())
            raw = actual
        target = collapse(path)
        totals[target] = totals.get(target, 0.) + weight
    return totals


class HistoryCTCTest(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(61)
        self.features = torch.randn(4, 4, dtype=torch.float64, generator=generator)
        self.logits = torch.randn(4, 3, dtype=torch.float64, generator=generator)
        self.model = HistoryCTC(4, 3, 5).double()

    def test_initialization_matches_ctc_even_when_a_phone_repeats(self):
        sequences = [(), (2,), (1, 1), (1, 2, 2), (1, 2, 1, 2), (1, 1, 1)]
        got = self.model(self.features, self.logits).sequence_logprobs(sequences)
        expected = ctc_sequence_logprobs(self.logits.log_softmax(-1), sequences)
        torch.testing.assert_close(got, expected, atol=1.e-12, rtol=1.e-12)

    def test_all_paths_sum_to_one_and_wide_search_matches_enumeration(self):
        with torch.no_grad():
            self.model.choices.weight.normal_()
            distribution = self.model(self.features, self.logits)
            totals = enumerate_paths(distribution)
            self.assertAlmostEqual(sum(totals.values()), 1., places=13)
            output = distribution.decode(width=81, top_n=81)
            self.assertEqual({item.tokens for item in output}, set(totals))
            np.testing.assert_allclose([np.exp(item.log_probability) for item in output],
                                       [totals[item.tokens] for item in output], atol=1.e-13)
            self.assertEqual([item.log_probability for item in output],
                             sorted((item.log_probability for item in output), reverse=True))

    def test_reachable_alignment_gradient_matches_finite_difference(self):
        with torch.no_grad():
            self.model.choices.weight.normal_()
        target = [(2, 2, 1)]
        distribution = self.model(self.features, self.logits)
        score = distribution.sequence_logprobs(target)[0]
        self.assertTrue(torch.isfinite(score))
        score.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters()))
        index = (0, 3)
        numerical = []
        with torch.no_grad():
            parameter = self.model.choices.weight
            old = parameter[index].item()
            for offset in (-1.e-5, 1.e-5):
                parameter[index] = old + offset
                modified = self.model(self.features, self.logits)
                numerical.append(float(np.log(enumerate_paths(modified)[target[0]])))
            parameter[index] = old
        self.assertAlmostEqual(parameter.grad[index].item(), (numerical[1] - numerical[0]) / 2.e-5, places=8)

    def test_observation_loss_preserves_timing_mass_and_pair_symmetry(self):
        with torch.no_grad():
            self.model.choices.weight.normal_()
        visible = self.model(self.features, self.logits)
        absent = self.model(self.features, self.logits, torch.zeros(len(self.features), dtype=torch.bool))
        torch.testing.assert_close(absent.base[:, 0], visible.base[:, 0])
        torch.testing.assert_close(absent.after_blank[:, 1], absent.after_blank[:, 2])
        pair = absent.sequence_logprobs([(1, 2), (2, 1)])
        torch.testing.assert_close(pair[0], pair[1])
        self.assertAlmostEqual(sum(enumerate_paths(absent).values()), 1., places=13)


if __name__ == '__main__':
    unittest.main()
