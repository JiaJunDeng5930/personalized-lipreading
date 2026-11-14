"""Black-box contracts for the publicly exported IPA sequence."""
import json
import os
from pathlib import Path
import subprocess
import sys


PROJECT = Path(os.environ.get('LIP3D_TEST_PROJECT', Path(__file__).resolve().parents[1]))


def run_cli(script, *arguments):
    environment = dict(os.environ, PYTHONPATH=str(PROJECT / 'src'),
                       OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    return subprocess.run([sys.executable, str(PROJECT / 'scripts' / script),
                           *map(str, arguments)], cwd=PROJECT, env=environment,
                          capture_output=True, text=True, timeout=60)


def successful_cli(script, *arguments):
    result = run_cli(script, *arguments)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    return path


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def contains_pinyin_field(value):
    if isinstance(value, dict):
        return any('pinyin' in key.lower() or contains_pinyin_field(child)
                   for key, child in value.items())
    if isinstance(value, list):
        return any(contains_pinyin_field(child) for child in value)
    return False


def test_public_labels_keep_aspiration_and_affricates_atomic():
    result = successful_cli('mandarin.py', 'labels', '--unit', 'ipa', '--text', '八怕七')
    labels = json.loads(result.stdout)
    assert labels['unit'] == 'ipa'
    assert labels['tokens'] == ['p', 'a', 'pʰ', 'a', 't͡ɕʰ', 'i']
    assert not contains_pinyin_field(labels)


def test_public_phone_score_counts_missing_sequences_as_deletions(tmp_path):
    references = write_rows(tmp_path / 'references.jsonl', [
        {'id': 'one', 'text': '八怕'},
        {'id': 'two', 'text': '七'},
    ])
    predictions = write_rows(tmp_path / 'predictions.jsonl', [
        {'id': 'one', 'unit': 'ipa', 'tokens': ['p', 'a', 'pʰ'],
         'greedy_tokens': ['p', 'a', 'pʰ']},
    ])
    output = tmp_path / 'score.json'
    successful_cli('mandarin.py', 'evaluate', '--unit', 'ipa',
                   '--manifest', references, '--predictions', predictions, '--output', output)
    score = json.loads(output.read_text())
    assert score['missing_predictions'] == 1
    assert score['phone_error']['reference_units'] == 6
    assert score['phone_error']['deletions'] == 3
    assert score['phone_error']['substitutions'] == 0
    assert score['phone_error']['insertions'] == 0
    assert score['phone_error']['error_rate'] == .5
    assert 'syllable_error' not in score
