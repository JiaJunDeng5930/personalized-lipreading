import json
from pathlib import Path
import subprocess
import sys

from lip3d.common import write_jsonl


ROOT = Path(__file__).resolve().parents[1]


def test_scores_first_sequence_and_counts_failed_and_missing_queries(tmp_path):
    refs = tmp_path / 'refs.jsonl'
    preds = tmp_path / 'preds.jsonl'
    output = tmp_path / 'result.json'
    write_jsonl(refs, [dict(id='present', ipa=['ã'] * 18),
                       dict(id='failed', ipa=['t͡ʃ']), dict(id='missing', ipa=['k'])])
    rows = [dict(id='present', status='ok', candidates=[dict(ipa=['ã'] * 18), dict(ipa=['k'])]),
            dict(id='failed', status='failed')]
    command = [sys.executable, str(ROOT / 'scripts/evaluate_ipa.py'), '--manifest', str(refs),
               '--predictions', str(preds), '--output', str(output)]
    write_jsonl(preds, rows)
    subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    report = json.loads(output.read_text())
    assert (report['queries'], report['errors'], report['reference_units']) == (3, 2, 20)
    assert (report['failed_predictions'], report['missing_predictions']) == (1, 1)
    assert report['deletions'] == 2
    assert report['per'] == .1
    assert report['below_ten_percent'] is False

    write_jsonl(preds, [*rows, dict(id='missing', ipa=['k'])])
    subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    assert json.loads(output.read_text())['below_ten_percent'] is True
