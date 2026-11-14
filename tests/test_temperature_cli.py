"""Probability temperature is verified independently through both public CLIs."""
import os
import subprocess
import sys

import numpy as np

from test_public_cli import ROOT, RECOGNIZER, run_command, write_jsonl


def read_posterior(path):
    with np.load(path, allow_pickle=False) as posterior:
        return posterior['logits'].copy(), posterior['log_probs'].copy()


def test_fixed_temperature_changes_only_the_probability_distribution(tmp_path):
    motion = ROOT / 'examples/selected_motion.npz'
    manifest = tmp_path / 'motion.jsonl'
    write_jsonl(manifest, [dict(id='public-temperature-example', split='test', features=str(motion))])
    observed = {}
    for temperature in (1.0, 1.5):
        single = tmp_path / f'single_{temperature}'
        batch = tmp_path / f'batch_{temperature}'
        run_command('-m', 'lip3d.cli', '--motion', motion, '--recognizer', RECOGNIZER,
                    '--output', single, '--temperature', str(temperature), '--threads', '1', '--device', 'cpu')
        run_command('scripts/predict.py', '--manifest', manifest, '--checkpoint', RECOGNIZER,
                    '--output', batch, '--temperature', str(temperature), '--beam', '8', '--top-n', '2')
        observed[temperature] = read_posterior(single / 'posterior.npz')
        batch_files = list(batch.glob('*.npz'))
        assert len(batch_files) == 1
        batch_logits, batch_log_probs = read_posterior(batch_files[0])
        logits, log_probs = observed[temperature]
        np.testing.assert_array_equal(batch_logits, logits)
        np.testing.assert_allclose(batch_log_probs, log_probs, atol=3e-6, rtol=1e-6)
        scaled = logits.astype(np.float64) / temperature
        expected = scaled - np.logaddexp.reduce(scaled, axis=-1, keepdims=True)
        np.testing.assert_allclose(log_probs, expected, atol=3e-6, rtol=1e-6)
        np.testing.assert_allclose(np.exp(log_probs).sum(-1), 1, atol=1e-6)
    np.testing.assert_array_equal(observed[1.0][0], observed[1.5][0])
    assert not np.array_equal(observed[1.0][1], observed[1.5][1])


def test_temperature_and_calibration_file_are_mutually_exclusive(tmp_path):
    motion = ROOT / 'examples/selected_motion.npz'
    manifest = tmp_path / 'motion.jsonl'
    write_jsonl(manifest, [dict(id='public-temperature-example', split='test', features=str(motion))])
    commands = [
        ['-m', 'lip3d.cli', '--motion', str(motion), '--recognizer', str(RECOGNIZER),
         '--output', str(tmp_path / 'single')],
        [str(ROOT / 'scripts/predict.py'), '--manifest', str(manifest), '--checkpoint', str(RECOGNIZER),
         '--output', str(tmp_path / 'batch')],
    ]
    for command in commands:
        result = subprocess.run([sys.executable, *command, '--temperature', '1.5',
                                 '--calibration', str(tmp_path / 'not_read.json')],
                                cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT / 'src')),
                                text=True, capture_output=True)
        assert result.returncode == 2
        assert 'not allowed with argument' in result.stderr
        assert '--temperature' in result.stderr and '--calibration' in result.stderr
