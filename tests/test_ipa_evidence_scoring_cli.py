"""Black-box probability scoring contracts, independent of recognizer internals."""
from collections import defaultdict
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


PROJECT = Path(os.environ.get('LIP3D_TEST_PROJECT', Path(__file__).resolve().parents[1]))


def run_cli(script, *arguments):
    environment = dict(os.environ, PYTHONPATH=str(PROJECT / 'src'),
                       OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    return subprocess.run([sys.executable, str(PROJECT / 'scripts' / script),
                           *map(str, arguments)], cwd=PROJECT, env=environment,
                          capture_output=True, text=True, timeout=60)


def export_record(directory, sample_id, probabilities, tokens):
    directory.mkdir(parents=True, exist_ok=True)
    posterior = directory / (sample_id + '.npz')
    evidence = directory / (sample_id + '.json')
    probabilities = np.asarray(probabilities, dtype=np.float64)
    with np.errstate(divide='ignore'):
        log_probs = np.log(probabilities)
    np.savez(posterior, log_probs=log_probs, symbols=np.asarray(['<blank>', 'l', 'k']),
             timestamps=np.arange(len(probabilities), dtype=np.float64) / 25)
    result = run_cli('ipa_evidence.py', 'export', '--posterior', posterior,
                     '--id', sample_id, '--output', evidence)
    assert result.returncode == 0, result.stdout + result.stderr
    return dict(id=sample_id, evidence=evidence.name, tokens=tokens)


def score_records(directory, records, name='score'):
    manifest = directory / (name + '_references.jsonl')
    manifest.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records),
                        encoding='utf-8')
    output = directory / (name + '.json')
    result = run_cli('score_ipa_evidence.py', '--manifest', manifest, '--output', output)
    return result, output


def successful_score(directory, records, name='score'):
    result, output = score_records(directory, records, name)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(output.read_text(encoding='utf-8'),
                      parse_constant=lambda value: pytest.fail(f'Non-JSON number: {value}'))


def sequence_probabilities(probabilities):
    result = defaultdict(float)
    for path in itertools.product(range(len(probabilities[0])), repeat=len(probabilities)):
        sequence = tuple(token for t, token in enumerate(path)
                         if token and (t == 0 or token != path[t - 1]))
        result[sequence] += math.prod(probabilities[t][token] for t, token in enumerate(path))
    return result


def test_probability_score_rewards_honest_ambiguity_on_balanced_queries(tmp_path):
    reports = []
    for label, probabilities in [('balanced', [[0, .5, .5]]),
                                 ('overconfident', [[0, .999, .001]])]:
        directory = tmp_path / label
        rows = [export_record(directory, 'first', probabilities, ['l']),
                export_record(directory, 'second', probabilities, ['k'])]
        report = successful_score(directory, rows)
        assert report['queries'] == 2
        assert report['reference_phones'] == 2
        reports.append(report)
    balanced, overconfident = reports
    assert balanced['mean_sequence_nll'] == pytest.approx(math.log(2), abs=1e-12)
    expected_overconfidence = -(math.log(.999) + math.log(.001)) / 2
    assert overconfident['mean_sequence_nll'] == pytest.approx(expected_overconfidence, abs=1e-12)
    assert balanced['mean_sequence_nll'] < overconfident['mean_sequence_nll']
    for report in reports:
        assert report['total_negative_log_likelihood'] == pytest.approx(2 * report['mean_sequence_nll'])
        assert report['nll_per_reference_phone'] == pytest.approx(report['mean_sequence_nll'])


def test_score_sums_all_ctc_alignments_and_ignores_candidate_summary(tmp_path):
    probabilities = [[.25, .5, .25], [.5, .25, .25], [.5, .5, 0]]
    targets = [('repeated', ['l', 'l'], (1, 1)),
               ('single', ['l'], (1,)),
               ('changing', ['k', 'l'], (2, 1))]
    rows = [export_record(tmp_path, sample_id, probabilities, tokens)
            for sample_id, tokens, _ in targets]
    report = successful_score(tmp_path, rows)
    distribution = sequence_probabilities(probabilities)
    expected = [-math.log(distribution[indices]) for _, _, indices in targets]
    assert distribution[(1, 1)] == .125
    assert report['queries'] == 3
    assert report['reference_phones'] == 5
    assert report['total_negative_log_likelihood'] == pytest.approx(sum(expected), abs=1e-12)
    assert report['mean_sequence_nll'] == pytest.approx(sum(expected) / 3, abs=1e-12)
    assert report['nll_per_reference_phone'] == pytest.approx(sum(expected) / 5, abs=1e-12)
    assert {record['id'] for record in report['records']} == {row['id'] for row in rows}
    by_id = {record['id']: record for record in report['records']}
    for (sample_id, tokens, indices), negative_log_likelihood in zip(targets, expected):
        record = by_id[sample_id]
        assert record['reference_phones'] == len(tokens)
        assert record['log_probability'] == pytest.approx(math.log(distribution[indices]), abs=1e-12)
        assert record['negative_log_likelihood'] == pytest.approx(negative_log_likelihood, abs=1e-12)
    for row in rows:
        evidence = tmp_path / row['evidence']
        payload = json.loads(evidence.read_text(encoding='utf-8'))
        payload['candidates'] = [dict(tokens=['k'], conditional_probability=1., log_probability=0.)]
        payload['retained_sequence_probability_mass'] = 1.
        evidence.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
    modified = successful_score(tmp_path, rows, 'changed_summary')
    for key in ('queries', 'reference_phones', 'total_negative_log_likelihood',
                'mean_sequence_nll', 'nll_per_reference_phone'):
        assert modified[key] == report[key]
    modified_by_id = {record['id']: record for record in modified['records']}
    assert modified_by_id.keys() == by_id.keys()
    for sample_id, original in by_id.items():
        for key in ('reference_phones', 'log_probability', 'negative_log_likelihood'):
            assert modified_by_id[sample_id][key] == original[key]


@pytest.mark.parametrize('invalid', ['zero_probability', 'unknown_phone', 'id_mismatch', 'empty_manifest'])
def test_invalid_scoring_request_does_not_publish_success(tmp_path, invalid):
    row = export_record(tmp_path, 'query', [[0, .5, .5]], ['l'])
    rows = [row]
    if invalid == 'zero_probability':
        row['tokens'] = ['l', 'l']
    elif invalid == 'unknown_phone':
        row['tokens'] = ['not-an-IPA-inventory-symbol']
    elif invalid == 'id_mismatch':
        row['id'] = 'different-query'
    else:
        rows = []
    result, output = score_records(tmp_path, rows)
    assert result.returncode != 0
    assert result.stderr.strip() or result.stdout.strip()
    assert not output.exists()
