"""Check the public posterior exporter against exhaustive CTC frame paths."""
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


PROJECT_ROOT = Path(os.environ.get(
    "LIP3D_PROJECT_ROOT", Path(__file__).resolve().parents[1]))


def enumerate_outputs(probabilities, timestamps):
    outputs = []
    for path in product(range(probabilities.shape[1]), repeat=len(probabilities)):
        probability = float(np.prod([
            probabilities[frame, label] for frame, label in enumerate(path)]))
        labels, emissions = [], []
        previous = 0
        for frame, label in enumerate(path):
            if label != 0 and label != previous:
                labels.append(label)
                emissions.append(timestamps[frame])
            previous = label
        outputs.append((probability, labels, emissions))
    return outputs


class PhoneMarginalsCLI(unittest.TestCase):
    def check_export(self, probabilities, timestamps, symbols, count=None):
        probabilities = np.asarray(probabilities, dtype=np.float64)
        timestamps = np.asarray(timestamps, dtype=np.float64)
        paths = enumerate_outputs(probabilities, timestamps)
        count_probability = np.zeros(len(probabilities) + 1)
        for weight, labels, _ in paths:
            count_probability[len(labels)] += weight
        selected = int(count_probability.argmax()) if count is None else count
        expected_positions = np.zeros((selected, len(symbols) - 1))
        expected_times = np.zeros(selected)
        for weight, labels, emissions in paths:
            if len(labels) == selected:
                for position, (label, timestamp) in enumerate(zip(labels, emissions)):
                    expected_positions[position, label - 1] += weight
                    expected_times[position] += weight * timestamp
        expected_positions /= count_probability[selected]
        expected_times /= count_probability[selected]

        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            posterior = directory / "observations.npz"
            output = directory / "phones.json"
            log_probs = np.full_like(probabilities, -np.inf)
            np.log(probabilities, out=log_probs, where=probabilities > 0)
            np.savez(posterior, log_probs=log_probs,
                     symbols=np.asarray(symbols), timestamps=timestamps)
            command = [sys.executable, str(PROJECT_ROOT / "scripts/ctc_phone_marginals.py"),
                       "--posterior", str(posterior), "--output", str(output)]
            if count is not None:
                command += ["--count", str(count)]
            # Running outside the repository exercises the file interface and
            # prevents the test from importing the implementation under test.
            subprocess.run(command, cwd=directory, check=True, capture_output=True,
                           text=True, env={**os.environ,
                                           "PYTHONPATH": str(PROJECT_ROOT / "src")})
            result = json.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(result["symbols"], list(symbols[1:]))
        np.testing.assert_allclose(result["count_probabilities"], count_probability,
                                   rtol=1e-8, atol=1e-10)
        lengths = np.arange(len(count_probability))
        mean = float(lengths @ count_probability)
        variance = float((lengths - mean) ** 2 @ count_probability)
        self.assertAlmostEqual(result["expected_count"], mean, places=8)
        self.assertAlmostEqual(result["count_variance"], variance, places=8)
        self.assertEqual(result["conditioned_count"], selected)
        self.assertAlmostEqual(result["count_probability"],
                               count_probability[selected], places=8)
        self.assertEqual([position["index"] for position in result["positions"]],
                         list(range(1, selected + 1)))
        actual_positions = np.asarray([
            position["probabilities"] for position in result["positions"]
        ], dtype=np.float64).reshape(selected, len(symbols) - 1)
        np.testing.assert_allclose(actual_positions, expected_positions,
                                   rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose([
            position["time_seconds"] for position in result["positions"]
        ], expected_times, rtol=1e-8, atol=1e-10)
        self.assertEqual(len(result["mode_tokens"]), selected)
        for token, probability in zip(result["mode_tokens"], actual_positions):
            self.assertIn(token, symbols[1:])
            self.assertGreaterEqual(probability[symbols.index(token) - 1],
                                    probability.max() - 1e-9)
        return result

    def test_ambiguous_phone_survives_larger_individual_blank(self):
        result = self.check_export([[0.4, 0.3, 0.3]], [1.25],
                                   ["<blank>", "l", "k"])
        self.assertEqual(result["conditioned_count"], 1)
        np.testing.assert_allclose(result["positions"][0]["probabilities"], [.5, .5])

    def test_blank_separates_two_occurrences_of_the_same_phone(self):
        result = self.check_export(
            [[0., 1., 0.], [0., 1., 0.], [1., 0., 0.],
             [0., 1., 0.], [0., 1., 0.]],
            [2., 2.04, 2.08, 2.12, 2.16], ["<blank>", "a", "u"])
        self.assertEqual(result["mode_tokens"], ["a", "a"])

    def test_length_and_position_probabilities_include_all_paths(self):
        probabilities = [[.35, .6, .05], [.5, .2, .3],
                         [.1, .55, .35], [.25, .15, .6]]
        for count in [None, 1, 3]:
            with self.subTest(conditioned_count=count):
                self.check_export(probabilities, [1., 1.04, 1.10, 1.23],
                                  ["<blank>", "a", "u"], count=count)

    def test_position_marginals_retain_dependent_alternatives(self):
        # At length two only l-k and k-l are possible. Each position is still
        # equally ambiguous; choosing one best path would lose this fact.
        result = self.check_export([[0., .5, .5], [0., .5, .5]],
                                   [.2, .24], ["<blank>", "l", "k"], count=2)
        np.testing.assert_allclose([
            position["probabilities"] for position in result["positions"]
        ], [[.5, .5], [.5, .5]])

    def test_blank_only_observation_has_no_phone_positions(self):
        result = self.check_export([[1., 0., 0.]] * 3,
                                   [0., .04, .08], ["<blank>", "a", "u"])
        self.assertEqual(result["positions"], [])


if __name__ == "__main__":
    unittest.main()
