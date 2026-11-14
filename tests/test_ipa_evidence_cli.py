"""Public posterior transport must preserve ambiguity, alignment and privacy."""
from collections import defaultdict
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


PROJECT = Path(os.environ.get('LIP3D_TEST_PROJECT', Path(__file__).resolve().parents[1]))


def export(posterior, output, public_id='opaque-reading'):
    environment = dict(os.environ, PYTHONPATH=str(PROJECT / 'src'),
                       OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    return subprocess.run(
        [sys.executable, str(PROJECT / 'scripts' / 'ipa_evidence.py'), 'export',
         '--posterior', str(posterior), '--id', public_id, '--output', str(output)],
        cwd=PROJECT, env=environment, capture_output=True, text=True, timeout=60)


def load_export(posterior, output, public_id='opaque-reading'):
    result = export(posterior, output, public_id)
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(output.read_text(encoding='utf-8'),
                         parse_constant=lambda value: pytest.fail(f'Non-JSON number: {value}'))
    assert payload['schema'] == 'lip3d.ipa-evidence.v1'
    assert payload['id'] == public_id
    assert payload['unit'] == 'ipa'
    assert 'posterior' in payload['probability_semantics'].lower()
    assert 'model' in payload['probability_semantics'].lower()
    lattice = payload['ctc_lattice']
    assert lattice['blank_index'] == 0
    log_probs = np.asarray([
        [float('-inf') if value is None else value for value in row]
        for row in lattice['log_probabilities']
    ])
    return payload, log_probs


def save_probabilities(path, probabilities, **extra_fields):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    with np.errstate(divide='ignore'):
        log_probs = np.log(probabilities)
    np.savez(path, log_probs=log_probs, symbols=np.asarray(['<blank>', 'l', 'k']),
             timestamps=np.arange(len(probabilities), dtype=np.float64) / 25, **extra_fields)
    return log_probs


def enumerate_sequence_distribution(probabilities):
    """Enumerate every alignment independently of the project's CTC code."""
    probabilities = np.asarray(probabilities)
    distribution = defaultdict(float)
    for path in itertools.product(range(probabilities.shape[1]), repeat=len(probabilities)):
        probability = float(np.prod([probabilities[t, token] for t, token in enumerate(path)]))
        sequence = tuple(token for t, token in enumerate(path)
                         if token != 0 and (t == 0 or token != path[t - 1]))
        distribution[sequence] += probability
    return {sequence: probability for sequence, probability in distribution.items() if probability > 0}


def test_equal_alternatives_remain_equal_and_private_metadata_stays_private(tmp_path):
    posterior = tmp_path / 'private_speaker_and_reference_filename.npz'
    expected = save_probabilities(posterior, [[0, .5, .5]],
                                  speaker=np.asarray('private_speaker_314159'),
                                  reference_text=np.asarray('未授权的查询原文_271828'))
    output = tmp_path / 'evidence.json'
    payload, log_probs = load_export(posterior, output)
    np.testing.assert_array_equal(log_probs, expected)
    assert payload['ctc_lattice']['log_probabilities'][0][0] is None
    assert enumerate_sequence_distribution(np.exp(log_probs)) == {(1,): .5, (2,): .5}
    text = output.read_text(encoding='utf-8')
    for private_value in (posterior.name, str(tmp_path), 'private_speaker_314159',
                          '未授权的查询原文_271828', 'reference_text'):
        assert private_value not in text


def test_complete_lattice_preserves_ctc_repeats_and_blank_alignments(tmp_path):
    probabilities = np.asarray([[.25, .5, .25], [.5, .25, .25], [.5, .5, 0]])
    posterior = tmp_path / 'posterior.npz'
    expected_log_probs = save_probabilities(posterior, probabilities)
    payload, log_probs = load_export(posterior, tmp_path / 'evidence.json')
    np.testing.assert_array_equal(log_probs, expected_log_probs)
    assert payload['ctc_lattice']['symbols'] == ['<blank>', 'l', 'k']
    assert payload['ctc_lattice']['timestamps_seconds'] == [0, .04, .08]
    expected = enumerate_sequence_distribution(probabilities)
    actual = enumerate_sequence_distribution(np.exp(log_probs))
    assert actual.keys() == expected.keys()
    for sequence, probability in expected.items():
        assert actual[sequence] == pytest.approx(probability, abs=1e-15)
    assert actual[(1, 1)] == pytest.approx(.125)
    assert sum(actual.values()) == pytest.approx(1)


def test_real_recording_posterior_is_exported_without_numeric_loss(tmp_path):
    supplied = os.environ.get('LIP3D_IPA_POSTERIOR')
    if supplied:
        posterior = Path(supplied)
    else:
        available = sorted((PROJECT / 'results/ipa/final/019/prediction/posteriors').glob('*.npz'))
        if not available:
            pytest.skip('Provide LIP3D_IPA_POSTERIOR or the delivered real IPA posterior archive')
        posterior = available[0]
    with np.load(posterior, allow_pickle=False) as data:
        expected_log_probs = data['log_probs'].copy()
        expected_symbols = data['symbols'].tolist()
        expected_timestamps = data['timestamps'].copy()
    payload, log_probs = load_export(posterior, tmp_path / 'real_evidence.json')
    np.testing.assert_array_equal(log_probs, expected_log_probs)
    np.testing.assert_array_equal(payload['ctc_lattice']['timestamps_seconds'], expected_timestamps)
    assert payload['ctc_lattice']['symbols'] == expected_symbols


@pytest.mark.parametrize('invalid', ['unnormalized', 'nan', 'time_count'])
def test_invalid_public_probability_input_does_not_publish_success(tmp_path, invalid):
    posterior = tmp_path / 'invalid.npz'
    log_probs = np.log(np.asarray([[.2, .4, .4]]))
    timestamps = np.asarray([0.])
    if invalid == 'unnormalized':
        log_probs[0, 0] = np.log(.8)
    elif invalid == 'nan':
        log_probs[0, 1] = np.nan
    else:
        timestamps = np.asarray([0., .04])
    np.savez(posterior, log_probs=log_probs, symbols=np.asarray(['<blank>', 'l', 'k']),
             timestamps=timestamps)
    output = tmp_path / 'evidence.json'
    result = export(posterior, output)
    assert result.returncode != 0
    assert result.stderr.strip() or result.stdout.strip()
    assert not output.exists()
