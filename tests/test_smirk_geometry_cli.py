"""Real-video contracts for the public SMIRK personal-calibration workflow."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


def write_rows(path, rows):
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return path


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def command(*arguments, success=True):
    environment = dict(os.environ)
    environment.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    environment['PYTHONPATH'] = str(ROOT / 'src') + os.pathsep + environment.get('PYTHONPATH', '')
    result = subprocess.run(
        [sys.executable, str(ROOT / 'scripts/smirk_geometry.py'), '--threads', '1',
         *map(str, arguments)],
        cwd=ROOT, env=environment, capture_output=True, text=True, timeout=180,
    )
    if success:
        assert result.returncode == 0, result.stdout + result.stderr
    return result


def predict(checkpoint, manifest, output):
    command('predict', '--checkpoint', checkpoint, '--manifest', manifest,
            '--output', output, '--split', 'validation', '--beam', 4, '--top-n', 2)
    rows = read_rows(output / 'predictions.jsonl')
    assert len(rows) == 1 and rows[0]['status'] == 'ok'
    posterior_files = list(output.glob('*.npz'))
    assert len(posterior_files) == 1
    with np.load(posterior_files[0], allow_pickle=False) as posterior:
        probabilities = posterior['log_probs'].copy()
    assert probabilities.ndim == 2 and len(probabilities) > 0
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(np.exp(probabilities).sum(axis=-1), 1, atol=1e-6)
    return probabilities


@pytest.fixture(scope='module')
def workflow(tmp_path_factory):
    names = ('LIP3D_SMIRK_MANIFEST', 'LIP3D_SMIRK_CHECKPOINT',
             'LIP3D_FACE_LANDMARKER', 'LIP3D_ADAPTABLE_BASE')
    if not all(os.environ.get(name) for name in names):
        pytest.skip('Real SMIRK acceptance requires ' + ', '.join(names))
    assets = {name: Path(os.environ[name]) for name in names}
    for name, path in assets.items():
        assert path.is_file(), f'{name}: {path}'
    candidates = read_rows(assets['LIP3D_SMIRK_MANIFEST'])
    speaker = next(row['speaker'] for row in candidates if row['split'] == 'calibration')
    support = [row for row in candidates
               if row['speaker'] == speaker and row['split'] == 'calibration'][:2]
    query = next(row for row in candidates
                 if row['speaker'] == speaker and row['split'] == 'validation')
    assert len(support) == 2 and query['id'] not in {row['id'] for row in support}
    root = tmp_path_factory.mktemp('smirk_real_video')
    raw_manifest = write_rows(root / 'videos.jsonl', [*support, query])
    extracted = root / 'extracted'
    command('extract', '--manifest', raw_manifest,
            '--checkpoint', assets['LIP3D_SMIRK_CHECKPOINT'],
            '--landmarks', assets['LIP3D_FACE_LANDMARKER'], '--output', extracted)
    rows = read_rows(extracted / 'manifest.jsonl')
    assert len(rows) == 3
    extracted_support = [row for row in rows if row['split'] == 'calibration']
    extracted_query = next(row for row in rows if row['split'] == 'validation')
    for row in rows:
        with np.load(row['features'], allow_pickle=False) as geometry:
            assert geometry['expression'].shape[1:] == (50,)
            assert geometry['pose'].shape[1:] == (6,)
            assert len(geometry['timestamps']) == len(geometry['expression'])
    calibration = write_rows(root / 'calibration.jsonl', extracted_support)
    initialized = root / 'initialized.pt'
    command('initialize', '--base', assets['LIP3D_ADAPTABLE_BASE'],
            '--manifest', calibration, '--output', initialized)
    adapted = root / 'adapted'
    command('adapt', '--base', initialized, '--manifest', calibration,
            '--output', adapted, '--steps', 2, '--batch-size', 2, '--budget-seconds', 8)
    assert (adapted / 'adapted.pt').is_file()
    return dict(root=root, assets=assets, raw_query=query, support=extracted_support,
                query=extracted_query, initialized=initialized,
                checkpoint=adapted / 'adapted.pt')


def test_real_video_to_phones_is_independent_of_query_references_and_audio(workflow):
    root, assets = workflow['root'], workflow['assets']
    original_manifest = write_rows(root / 'original_query.jsonl', [workflow['query']])
    original = predict(workflow['checkpoint'], original_manifest, root / 'original_prediction')

    silent_video = root / 'silent_query.mkv'
    strip = subprocess.run(
        ['ffmpeg', '-v', 'error', '-y', '-i', workflow['raw_query']['video'],
         '-map', '0:v:0', '-c:v', 'copy', '-an', str(silent_video)],
        capture_output=True, text=True, timeout=60,
    )
    assert strip.returncode == 0, strip.stderr
    anonymous_query = {
        'id': workflow['query']['id'], 'speaker': workflow['query']['speaker'],
        'split': 'validation', 'video': str(silent_video),
    }
    silent_manifest = write_rows(root / 'silent_video.jsonl', [anonymous_query])
    silent_geometry = root / 'silent_geometry'
    command('extract', '--manifest', silent_manifest,
            '--checkpoint', assets['LIP3D_SMIRK_CHECKPOINT'],
            '--landmarks', assets['LIP3D_FACE_LANDMARKER'], '--output', silent_geometry)
    stripped = predict(workflow['checkpoint'], silent_geometry / 'manifest.jsonl',
                       root / 'stripped_prediction')
    np.testing.assert_array_equal(original, stripped)

    # A real mixed manifest may contain query recordings unavailable during calibration.
    # Neither initialization nor personal training may open their feature files or text.
    unreadable_query = dict(workflow['query'], features=str(root / 'unavailable_query.npz'),
                            video=str(root / 'unavailable_query.mp4'), audio=str(root / 'missing.wav'),
                            text=None, word_spans=None)
    mixed = write_rows(root / 'mixed.jsonl', [*workflow['support'], unreadable_query])
    initialized = root / 'mixed_initialized.pt'
    command('initialize', '--base', assets['LIP3D_ADAPTABLE_BASE'],
            '--manifest', mixed, '--output', initialized)
    adapted = root / 'mixed_adapted'
    command('adapt', '--base', initialized, '--manifest', mixed, '--output', adapted,
            '--steps', 2, '--batch-size', 2, '--budget-seconds', 8)
    mixed_prediction = predict(adapted / 'adapted.pt', original_manifest, root / 'mixed_prediction')
    np.testing.assert_array_equal(original, mixed_prediction)


def test_actual_video_frames_and_prompt_time_cannot_be_underreported(workflow):
    root = workflow['root']
    underreported = [dict(row, duration_seconds=0.01) for row in workflow['support']]
    manifest = write_rows(root / 'underreported.jsonl', underreported)
    output = root / 'over_budget'
    result = command('adapt', '--base', workflow['initialized'], '--manifest', manifest,
                     '--output', output, '--steps', 2, '--batch-size', 2,
                     '--budget-seconds', 6.5, success=False)
    assert result.returncode != 0
    assert 'budget' in (result.stdout + result.stderr).lower()
    assert not (output / 'adapted.pt').exists()


def test_a_real_spectre_cache_is_not_accepted_as_smirk_geometry(workflow):
    root = workflow['root']
    manifest = write_rows(root / 'wrong_extractor.jsonl', [workflow['raw_query']])
    output = root / 'wrong_extractor'
    result = command('predict', '--checkpoint', workflow['checkpoint'],
                     '--manifest', manifest, '--output', output, '--split', 'validation',
                     '--beam', 4, '--top-n', 2, success=False)
    assert result.returncode != 0
    assert not list(output.glob('*.npz'))


def test_an_empty_requested_query_partition_is_not_a_success(workflow):
    root = workflow['root']
    manifest = write_rows(root / 'no_test_partition.jsonl', [workflow['query']])
    output = root / 'empty_prediction'
    result = command('predict', '--checkpoint', workflow['checkpoint'],
                     '--manifest', manifest, '--output', output, '--split', 'test',
                     '--beam', 4, '--top-n', 2, success=False)
    assert result.returncode != 0
    assert not list(output.glob('*.npz'))
