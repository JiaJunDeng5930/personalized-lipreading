"""Personal first-stage calibration, exercised only through public commands."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from test_public_cli import ROOT, run_command, write_jsonl


@pytest.fixture(scope='module')
def personal_video_session(tmp_path_factory):
    manifest = os.environ.get('LIP3D_GEOMETRY_MANIFEST')
    spectre = os.environ.get('LIP3D_SPECTRE_CHECKPOINT')
    landmarks = os.environ.get('LIP3D_LANDMARKS')
    if not all((manifest, spectre, landmarks)):
        pytest.skip('Video calibration acceptance needs real spatial caches, SPECTRE, and landmarks')
    rows = [json.loads(line) for line in Path(manifest).read_text().splitlines() if line]
    support = [row for row in rows if row['split'] == 'calibration'][:2]
    assert len(support) == 2
    output = tmp_path_factory.mktemp('personal_expression')
    write_jsonl(output / 'support.jsonl', support)
    run_command('scripts/adapt_speaker.py', '--checkpoint', ROOT / 'checkpoints/phoneme_adaptable_base.pt',
                '--manifest', output / 'support.jsonl', '--output', output / 'initial',
                '--steps', '0', '--budget-seconds', '8', '--threads', '1', '--device', 'cpu')
    return output, support, Path(spectre), Path(landmarks)


def calibrate(session, manifest, output, budget='8', check=True):
    initial, _, spectre, _ = session
    return run_command('scripts/calibrate_expression.py', '--recognizer', initial / 'initial/adapted.pt',
                       '--spectre-checkpoint', spectre, '--manifest', manifest, '--output', output,
                       '--steps', '2', '--budget-seconds', budget, '--threads', '1', '--device', 'cpu',
                       check=check)


def cached_inference(session, manifest, candidate, output):
    _, _, spectre, _ = session
    run_command('scripts/apply_expression.py', '--manifest', manifest,
                '--spectre-checkpoint', spectre, '--expression-checkpoint', candidate / 'expression.pt',
                '--output', output / 'motion', '--split', 'calibration')
    motions = [json.loads(line) for line in (output / 'motion/manifest.jsonl').read_text().splitlines()]
    run_command('-m', 'lip3d.cli', '--motion', motions[0]['features'],
                '--recognizer', candidate / 'recognizer.pt', '--output', output / 'inference',
                '--device', 'cpu', '--threads', '1')
    with np.load(output / 'inference/posterior.npz') as posterior:
        return posterior['log_probs'].copy()


def test_paired_personal_head_runs_from_cached_motion_and_video(tmp_path, personal_video_session):
    initial, support, spectre, landmarks = personal_video_session
    candidate = tmp_path / 'calibrated'
    calibrate(personal_video_session, initial / 'support.jsonl', candidate)
    report = json.loads((candidate / 'calibration.json').read_text())
    assert report['recordings'] == 2
    assert report['total_calibration_seconds'] == pytest.approx(8)
    assert report['updates'] == 2
    cached = cached_inference(personal_video_session, initial / 'support.jsonl', candidate, tmp_path / 'cached')
    run_command('-m', 'lip3d.cli', '--video', support[0]['video'],
                '--recognizer', candidate / 'recognizer.pt', '--expression-checkpoint', candidate / 'expression.pt',
                '--spectre-checkpoint', spectre, '--landmarks', landmarks, '--precision', 'bfloat16',
                '--output', tmp_path / 'video', '--device', 'cpu', '--threads', '1')
    with np.load(tmp_path / 'video/posterior.npz') as posterior:
        np.testing.assert_allclose(posterior['log_probs'], cached, atol=2e-5)
        np.testing.assert_allclose(np.exp(posterior['log_probs']).sum(-1), 1, atol=2e-6)
    assert not (tmp_path / 'video/text.json').exists()
    rejected = run_command('-m', 'lip3d.cli', '--motion', support[0]['features'],
                           '--recognizer', candidate / 'recognizer.pt', '--output', tmp_path / 'unpaired',
                           '--device', 'cpu', '--threads', '1', check=False)
    assert rejected.returncode != 0
    assert not (tmp_path / 'unpaired/posterior.npz').exists()


def test_query_material_does_not_enter_geometry_calibration(tmp_path, personal_video_session):
    _, support, _, _ = personal_video_session
    actual = []
    for index, reference in enumerate(('PRIVATE_REFERENCE_71925', 'DIFFERENT_QUERY_83126')):
        manifest = tmp_path / f'support_{index}.jsonl'
        query = dict(support[0], id='query', split='test', text=reference,
                     features=str(tmp_path / f'absent_{index}.npz'))
        write_jsonl(manifest, [*support, query])
        candidate = tmp_path / f'candidate_{index}'
        calibrate(personal_video_session, manifest, candidate)
        actual.append(cached_inference(personal_video_session, manifest, candidate, tmp_path / f'output_{index}'))
    np.testing.assert_array_equal(*actual)


def test_geometry_calibration_preserves_the_reading_time_budget(tmp_path, personal_video_session):
    initial, _, _, _ = personal_video_session
    output = tmp_path / 'over_budget'
    result = calibrate(personal_video_session, initial / 'support.jsonl', output, budget='6.5', check=False)
    assert result.returncode != 0
    assert 'Calibration time budget exceeded' in result.stderr
    assert not (output / 'recognizer.pt').exists()
    assert not (output / 'expression.pt').exists()


def test_original_motion_without_encoder_cache_requests_reextraction(tmp_path, personal_video_session):
    _, support, _, _ = personal_video_session
    ordinary_motion = tmp_path / 'ordinary_motion.npz'
    with np.load(support[0]['features']) as source:
        np.savez_compressed(ordinary_motion, **{key: source[key] for key in source.files
                                                if key not in ('spectre_spatial', 'spectre_base')})
    manifest = tmp_path / 'ordinary_motion.jsonl'
    write_jsonl(manifest, [dict(support[0], features=str(ordinary_motion)), support[1]])
    output = tmp_path / 'requires_encoder_cache'
    result = calibrate(personal_video_session, manifest, output, check=False)
    assert result.returncode != 0
    assert '--cache-encoder-features' in result.stderr
    assert not (output / 'recognizer.pt').exists()
