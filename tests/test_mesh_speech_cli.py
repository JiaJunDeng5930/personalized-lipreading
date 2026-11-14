"""Public video and calibration behavior; no model implementation is imported."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from test_public_cli import run_command, write_jsonl


@pytest.fixture(scope='module')
def session():
    names = ['LIP3D_MESH_MANIFEST', 'LIP3D_MESH_CHECKPOINT', 'LIP3D_MESH_BACKBONE',
             'LIP3D_MESH_GEOMETRY', 'LIP3D_THUNDER_SOURCE', 'LIP3D_SPECTRE_CHECKPOINT', 'LIP3D_LANDMARKS']
    values = [os.environ.get(name) for name in names]
    if not all(values):
        pytest.skip('Mesh speech acceptance requires the declared real video, prior and geometry assets')
    paths = dict(zip(names, map(Path, values)))
    rows = [json.loads(line) for line in paths['LIP3D_MESH_MANIFEST'].read_text().splitlines() if line]
    support = [row for row in rows if row['split'] == 'calibration'][:2]
    query = next(row for row in rows if row['split'] == 'validation')
    return paths, support, query


def predict(checkpoint, query, output):
    manifest = output.parent / (output.name + '.jsonl')
    public = {key: query[key] for key in ['id', 'split', 'mesh_features']}
    write_jsonl(manifest, [public])
    run_command('scripts/mesh_speech.py', 'predict', '--manifest', manifest,
                '--split', 'validation', '--checkpoint', checkpoint, '--output', output,
                '--beam', '8', '--top-n', '2')
    posterior = next(output.glob('*.npz'))
    with np.load(posterior) as values:
        return values['log_probs'].copy()


def test_reading_budget_and_query_isolation(tmp_path, session):
    _, support, query = session
    predictions = []
    for index in range(2):
        ignored = dict(query, text=f'PRIVATE_QUERY_REFERENCE_{index}',
                       mesh_features=str(tmp_path / f'unread_query_{index}.npz'))
        manifest = tmp_path / f'readings_{index}.jsonl'
        write_jsonl(manifest, [*support, ignored])
        output = tmp_path / f'calibration_{index}'
        run_command('scripts/mesh_speech.py', 'adapt', '--manifest', manifest,
                    '--steps', '3', '--budget-seconds', '8', '--output', output)
        report = json.loads((output / 'training.json').read_text())
        assert report['recorded_seconds'] == pytest.approx(6)
        assert report['total_calibration_seconds'] == pytest.approx(8)
        assert set(report['calibration_ids']) == {row['id'] for row in support}
        predictions.append(predict(output / 'checkpoint.pt', query, tmp_path / f'query_{index}'))
    np.testing.assert_array_equal(*predictions)
    rejected = run_command('scripts/mesh_speech.py', 'adapt', '--manifest', manifest,
                           '--steps', '3', '--budget-seconds', '7.9', '--output', tmp_path / 'over_budget',
                           check=False)
    assert rejected.returncode != 0
    assert 'Calibration time budget exceeded' in rejected.stderr
    assert not (tmp_path / 'over_budget/checkpoint.pt').exists()


def test_video_phonemes_do_not_require_audio(tmp_path, session):
    paths, _, query = session
    muted = tmp_path / 'muted.mkv'
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-fflags', '+genpts', '-i', query['video'],
                    '-map', '0:v:0', '-c:v', 'copy', '-an', str(muted)], check=True, timeout=60)
    actual = []
    for index, video in enumerate([query['video'], muted]):
        output = tmp_path / f'video_{index}'
        run_command('scripts/mesh_speech_video.py', '--video', video,
                    '--spectre-checkpoint', paths['LIP3D_SPECTRE_CHECKPOINT'],
                    '--landmarks', paths['LIP3D_LANDMARKS'],
                    '--thunder-source', paths['LIP3D_THUNDER_SOURCE'],
                    '--backbone', paths['LIP3D_MESH_BACKBONE'],
                    '--geometry', paths['LIP3D_MESH_GEOMETRY'],
                    '--checkpoint', paths['LIP3D_MESH_CHECKPOINT'], '--output', output,
                    '--beam', '8', '--top-n', '2', timeout=180)
        with np.load(output / 'posterior.npz') as values:
            actual.append(values['log_probs'].copy())
        assert json.loads((output / 'run.json').read_text())['status'] == 'request_exported'
        assert not (output / 'text.json').exists()
    np.testing.assert_array_equal(*actual)


def test_wrong_query_split_is_an_error(tmp_path, session):
    paths, _, query = session
    manifest = tmp_path / 'queries.jsonl'
    write_jsonl(manifest, [query])
    result = run_command('scripts/mesh_speech.py', 'predict', '--manifest', manifest,
                         '--split', 'test', '--checkpoint', paths['LIP3D_MESH_CHECKPOINT'],
                         '--output', tmp_path / 'empty', check=False)
    assert result.returncode != 0
    assert 'No queries found' in result.stderr
    assert not (tmp_path / 'empty/predictions.jsonl').exists()
