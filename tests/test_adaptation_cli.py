"""Personal calibration contracts exercised through the public commands."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from test_public_cli import ROOT, RECOGNIZER, run_command, write_jsonl


@pytest.fixture(scope='module')
def calibration_recordings():
    path = os.environ.get('LIP3D_TEST_MANIFEST')
    if not path:
        pytest.skip('Personal calibration acceptance needs real extracted LIP3D_TEST_MANIFEST')
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line]
    support = [dict(row, split='calibration') for row in rows
               if row['split'] == 'train' and Path(row['features']).is_file()][:2]
    assert len(support) == 2
    assert support[0]['speaker'] == support[1]['speaker']
    return support


def adapt(manifest, output, budget='8'):
    run_command('scripts/adapt_speaker.py', '--checkpoint', RECOGNIZER,
                '--manifest', manifest, '--output', output, '--steps', '2',
                '--budget-seconds', budget, '--prompt-overhead-seconds', '1',
                '--no-augment', '--threads', '1', '--device', 'cpu')
    return output / 'adapted.pt'


def infer(checkpoint, motion, output):
    run_command('-m', 'lip3d.cli', '--motion', motion, '--recognizer', checkpoint,
                '--output', output, '--device', 'cpu', '--threads', '1')
    with np.load(output / 'posterior.npz') as posterior:
        return posterior['log_probs'].copy()


def test_personal_model_uses_only_the_budgeted_calibration(tmp_path, calibration_recordings):
    manifest = tmp_path / 'support.jsonl'
    write_jsonl(manifest, calibration_recordings)
    checkpoint = adapt(manifest, tmp_path / 'adapted')
    report = json.loads((tmp_path / 'adapted/adaptation.json').read_text())
    recorded = 0
    for row in calibration_recordings:
        with np.load(row['features']) as recording:
            timestamps = recording['timestamps']
            recorded += timestamps[-1] - timestamps[0] + np.median(np.diff(timestamps))
    assert report['recordings'] == 2
    assert report['recorded_seconds'] == pytest.approx(recorded)
    assert report['total_calibration_seconds'] == pytest.approx(recorded + 2)
    probabilities = np.exp(infer(checkpoint, calibration_recordings[0]['features'], tmp_path / 'inference'))
    np.testing.assert_allclose(probabilities.sum(-1), 1, atol=1e-6)


def test_query_text_and_motion_cannot_change_personal_calibration(tmp_path, calibration_recordings):
    predictions = []
    for index, reference in enumerate(['unreadable_reference_731', 'another_unreadable_reference_592']):
        manifest = tmp_path / f'manifest_{index}.jsonl'
        query = dict(calibration_recordings[0], id='held-out-query', split='test',
                     text=reference, features=str(tmp_path / f'missing_query_{index}.npz'))
        write_jsonl(manifest, [*calibration_recordings, query])
        checkpoint = adapt(manifest, tmp_path / f'adapted_{index}')
        predictions.append(infer(checkpoint, calibration_recordings[1]['features'],
                                 tmp_path / f'predictions_{index}'))
    np.testing.assert_array_equal(*predictions)


def test_calibration_budget_includes_time_between_prompts(tmp_path, calibration_recordings):
    manifest = tmp_path / 'support.jsonl'
    write_jsonl(manifest, calibration_recordings)
    output = tmp_path / 'over_budget'
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/adapt_speaker.py'),
                             '--checkpoint', str(RECOGNIZER), '--manifest', str(manifest),
                             '--output', str(output), '--steps', '0', '--budget-seconds', '6.5',
                             '--prompt-overhead-seconds', '1', '--threads', '1', '--device', 'cpu'],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'Calibration time budget exceeded' in result.stderr
    assert not (output / 'adapted.pt').exists()


def test_word_supervision_requires_alignment_for_each_recording(tmp_path, calibration_recordings):
    rows = [dict(row) for row in calibration_recordings]
    rows[0].pop('word_spans')
    manifest = tmp_path / 'missing_word_alignment.jsonl'
    write_jsonl(manifest, rows)
    output = tmp_path / 'unaligned'
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/adapt_speaker.py'),
                             '--checkpoint', str(RECOGNIZER), '--manifest', str(manifest),
                             '--output', str(output), '--steps', '0', '--budget-seconds', '8',
                             '--word-aux', '--threads', '1', '--device', 'cpu'],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'requires word_spans for every calibration recording' in result.stderr
    assert not (output / 'adapted.pt').exists()
