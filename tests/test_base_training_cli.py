"""Acceptance of base training through public commands on real recordings."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from test_public_cli import RECOGNIZER, run_command, write_jsonl


@pytest.fixture(scope='module')
def base_rows():
    manifest = os.environ.get('LIP3D_BASE_MANIFEST')
    if manifest is None:
        pytest.skip('Base acceptance needs LIP3D_BASE_MANIFEST containing two real training speakers')
    path = Path(manifest).resolve()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    speakers = sorted({row['speaker'] for row in rows if row['split'] == 'train'})
    assert len(speakers) >= 2
    selected = []
    for speaker in speakers[:2]:
        available = [row for row in rows if row['speaker'] == speaker and row['split'] == 'train'
                     and Path(row['features']).is_file()]
        assert len(available) >= 5
        selected.extend(available[:5])
    query = next(row for row in rows if row['split'] != 'train' and Path(row['features']).is_file())
    return selected + [query]


@pytest.mark.parametrize('method', ['supervised', 'first-order-maml'])
def test_base_export_and_held_out_answer_isolation(tmp_path, base_rows, method):
    manifest = tmp_path / 'original.jsonl'
    poisoned = tmp_path / 'changed.jsonl'
    write_jsonl(manifest, base_rows)
    changed = [dict(row, text='PRIVATE_REFERENCE_orange_submarine_684923', features='/absent/private.npz')
               if row['split'] != 'train' else row for row in base_rows]
    write_jsonl(poisoned, changed)
    posterior = []
    for name, source in [('original', manifest), ('changed', poisoned)]:
        trained = tmp_path / name
        run_command('scripts/train_adaptable_base.py', '--manifest', source,
                    '--initialize', RECOGNIZER, '--output', trained, '--method', method,
                    '--episodes', '2', '--support-size', '3', '--query-size', '2',
                    '--inner-steps', '1', '--threads', '1', '--no-augment')
        inference = tmp_path / (name + '_inference')
        run_command('-m', 'lip3d.cli', '--motion', base_rows[-1]['features'],
                    '--recognizer', trained / 'checkpoint.pt', '--output', inference,
                    '--device', 'cpu', '--threads', '1')
        with np.load(inference / 'posterior.npz', allow_pickle=False) as result:
            posterior.append(result['log_probs'].copy())
        report = json.loads((trained / 'training.json').read_text())
        assert set(report['train_ids']) == {row['id'] for row in base_rows if row['split'] == 'train'}
    np.testing.assert_array_equal(*posterior)
