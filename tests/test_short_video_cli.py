"""Reject video too short for phoneme inference through public entry points."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from test_public_cli import RECOGNIZER, read_json, run_command, write_jsonl


@pytest.fixture(scope='module')
def two_frame_video(tmp_path_factory):
    source = os.environ.get('LIP3D_TEST_VIDEO')
    spectre = os.environ.get('LIP3D_SPECTRE_CHECKPOINT')
    landmarks = os.environ.get('LIP3D_LANDMARKS')
    # DEFENSE: video acceptance cannot run without the declared external model and recording assets.
    if not all((source, spectre, landmarks)):
        pytest.skip('Short-video acceptance needs a real recording, SPECTRE, and landmarks')
    directory = tmp_path_factory.mktemp('two_frame_video')
    short = directory / 'two_frames.mkv'
    subprocess.run([
        'ffmpeg', '-v', 'error', '-i', source, '-an', '-frames:v', '2',
        '-c:v', 'ffv1', str(short),
    ], check=True, capture_output=True, timeout=60)
    probe = subprocess.run([
        'ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=nb_read_frames', '-of', 'json', str(short),
    ], check=True, capture_output=True, text=True, timeout=30)
    assert int(json.loads(probe.stdout)['streams'][0]['nb_read_frames']) == 2
    return short, Path(source), Path(spectre), Path(landmarks)


def test_batch_rejects_short_video_and_finishes_valid_recording(tmp_path, two_frame_video):
    short, source, spectre, landmarks = two_frame_video
    short_motion, valid_motion = tmp_path / 'short.npz', tmp_path / 'valid.npz'
    manifest, status = tmp_path / 'videos.jsonl', tmp_path / 'status.jsonl'
    write_jsonl(manifest, [
        dict(id='short', split='test', video=str(short), features=str(short_motion)),
        dict(id='valid', split='test', video=str(source), features=str(valid_motion)),
    ])
    result = run_command(
        'scripts/extract_motion.py', '--manifest', manifest,
        '--checkpoint', spectre, '--landmarks', landmarks, '--status', status,
        '--precision', 'bfloat16', '--batch-size', '16', '--threads', '1',
        '--device', 'cpu', check=False,
    )
    assert result.returncode != 0, result.stdout + result.stderr
    rows = [json.loads(line) for line in status.read_text().splitlines()]
    assert [(row['id'], row['status']) for row in rows] == [('short', 'failed'), ('valid', 'ok')]
    assert rows[0]['error']
    summary = read_json(Path(str(status) + '.summary.json'))
    assert {key: summary[key] for key in ('status', 'total', 'processed', 'succeeded', 'failed')} == {
        'status': 'failed', 'total': 2, 'processed': 2, 'succeeded': 1, 'failed': 1,
    }
    assert not short_motion.exists()
    with np.load(valid_motion, allow_pickle=False) as motion:
        assert len(motion['timestamps']) >= 5
        assert np.isfinite(motion['expression']).all()
        assert (np.diff(motion['timestamps']) > 0).all()


def test_short_video_does_not_export_motion_or_llm_request(tmp_path, two_frame_video):
    short, _, spectre, landmarks = two_frame_video
    output = tmp_path / 'inference'
    result = run_command(
        '-m', 'lip3d.cli', '--video', short, '--recognizer', RECOGNIZER,
        '--spectre-checkpoint', spectre, '--landmarks', landmarks,
        '--precision', 'bfloat16', '--batch-size', '16', '--threads', '1',
        '--device', 'cpu', '--output', output, check=False,
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert read_json(output / 'run.json')['status'] not in {'ok', 'request_exported'}
    for name in ('motion.npz', 'posterior.npz', 'phonemes.json', 'llm_request.json', 'text.json'):
        assert not (output / name).exists(), name
