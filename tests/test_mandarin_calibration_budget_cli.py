"""A fixed reading budget survives repeated public-CLI personal training."""
import os
from pathlib import Path

import pytest

from test_mandarin_cli import read_rows, run_script, write_rows


def test_personal_continuation_reuses_the_same_budgeted_readings(tmp_path):
    fixture = os.environ.get('LIP3D_MANDARIN_REAL_MANIFEST')
    if fixture is None:
        pytest.skip('Set LIP3D_MANDARIN_REAL_MANIFEST to real source/calibration recordings')
    rows = read_rows(Path(fixture))
    source = [row for row in rows if row['split'] == 'train']
    calibration = [row for row in rows if row['split'] == 'calibration']
    pairs = [(a, b) for a in calibration for b in calibration
             if a['speaker'] == b['speaker'] and a['id'] != b['id']]
    if not pairs:
        pytest.skip('The real fixture needs two distinct readings from one calibration speaker')
    first, second = pairs[0]
    assert source and first['speaker'] not in {row['speaker'] for row in source}

    source_path = write_rows(tmp_path / 'source.jsonl', source)
    first_path = write_rows(tmp_path / 'first.jsonl', [first])
    second_path = write_rows(tmp_path / 'second.jsonl', [second])
    # Each reading fits separately, but asking the user for both exceeds the cap.
    durations = [float(row['duration_seconds']) + 1 for row in (first, second)]
    budget = max(durations) + .05
    assert sum(durations) > budget

    base, personal, continued = [tmp_path / name for name in ('base', 'personal', 'continued')]
    run_script('mandarin.py', '--threads', '1', 'train', '--manifest', source_path,
               '--output', base, '--steps', '0', '--batch-size', '1')
    run_script('mandarin.py', '--threads', '1', 'train', '--manifest', first_path,
               '--base', base / 'checkpoint.pt', '--output', personal,
               '--steps', '0', '--batch-size', '1', '--budget-seconds', budget)
    run_script('mandarin.py', '--threads', '1', 'train', '--manifest', first_path,
               '--base', personal / 'checkpoint.pt', '--output', continued,
               '--steps', '0', '--batch-size', '1', '--budget-seconds', budget)
    assert (continued / 'checkpoint.pt').is_file()

    changed = tmp_path / 'changed'
    run_script('mandarin.py', '--threads', '1', 'train', '--manifest', second_path,
               '--base', continued / 'checkpoint.pt', '--output', changed,
               '--steps', '0', '--batch-size', '1', '--budget-seconds', budget, success=False)
    assert not (changed / 'checkpoint.pt').exists()
