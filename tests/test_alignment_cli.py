"""Calibrate from real speech through the public CLI and independent word labels."""
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from test_public_cli import run_command, write_jsonl


@pytest.fixture(scope='module')
def alignment_assets():
    model = os.environ.get('LIP3D_ALIGNMENT_MODEL')
    data = os.environ.get('LIP3D_GRID_DATA')
    if not model or not data:
        pytest.skip('Set LIP3D_ALIGNMENT_MODEL and LIP3D_GRID_DATA for real acoustic alignment')
    video = Path(data) / 's2/pgaq7p.mpg'
    annotation = Path(data) / 'alignments/s2/pgaq7p.align'
    assert video.is_file() and annotation.is_file() and Path(model).is_dir()
    spans = [line.split() for line in annotation.read_text().splitlines() if line.strip()]
    spans = [dict(start=int(start) / 25000, end=int(end) / 25000, text=word)
             for start, end, word in spans if word not in ('sil', 'sp')]
    return model, video, spans


def align(tmp_path, model, rows, name='aligned', check=True):
    manifest = tmp_path / f'{name}.jsonl'
    write_jsonl(manifest, rows)
    output = tmp_path / name
    process = run_command('scripts/align_calibration.py', '--manifest', manifest,
                          '--model-directory', model, '--output', output,
                          '--profile', 'grid', '--threads', '1', check=check)
    values = ([json.loads(line) for line in (output / 'manifest.jsonl').read_text().splitlines()]
              if process.returncode == 0 else [])
    return process, values, output


def test_known_reading_is_aligned_without_existing_boundaries_or_query_access(tmp_path, alignment_assets):
    model, video, reference = alignment_assets
    text = ' '.join(span['text'] for span in reference)
    row = dict(id='calibration', speaker='s2', split='calibration', video=str(video), text=text)
    query = dict(id='held-out', split='test', video='/missing/query/audio.mpg', text='privatequery')
    _, first, _ = align(tmp_path, model, [row, query], 'first')
    corrupted = dict(row, word_spans=[dict(text='wrong', start=99, end=-1)])
    _, second, output = align(tmp_path, model, [corrupted, dict(query, text='changedanswer')], 'second')
    assert first == second
    assert len(first) == 1 and first[0]['text'] == text and first[0]['split'] == 'calibration'
    spans = first[0]['word_spans']
    assert [span['text'] for span in spans] == [span['text'] for span in reference]
    errors = [abs(a[key] - b[key]) for a, b in zip(spans, reference) for key in ('start', 'end')]
    assert np.median(errors) < 0.12 and np.quantile(errors, 0.95) < 0.25
    assert all(0 <= span['start'] < span['end'] <= 3 for span in spans)
    report = json.loads((output / 'alignment.json').read_text())
    assert report['recordings'] == 1 and report['words'] == len(reference)
    assert report['reference_boundaries_used'] is False


def test_audio_timestamps_are_mapped_to_the_video_clock(tmp_path, alignment_assets):
    model, video, reference = alignment_assets
    shifted = tmp_path / 'shifted.mkv'
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-itsoffset', '0.4',
                    '-i', str(video), '-map', '0:v:0', '-map', '1:a:0',
                    '-c:v', 'ffv1', '-threads', '1', '-c:a', 'pcm_s16le',
                    str(shifted)], check=True, capture_output=True)
    text = ' '.join(span['text'] for span in reference)
    rows = [dict(id=name, speaker='s2', split='calibration', video=str(path), text=text)
            for name, path in [('original', video), ('shifted', shifted)]]
    _, aligned, _ = align(tmp_path, model, rows)
    for before, after in zip(aligned[0]['word_spans'], aligned[1]['word_spans']):
        assert after['text'] == before['text']
        assert after['start'] - before['start'] == pytest.approx(0.4, abs=0.03)
        assert after['end'] - before['end'] == pytest.approx(0.4, abs=0.03)


def test_missing_calibration_audio_cannot_produce_training_boundaries(tmp_path, alignment_assets):
    model, video, reference = alignment_assets
    silent = tmp_path / 'no_audio.mpg'
    subprocess.run(['ffmpeg', '-v', 'error', '-i', str(video), '-an', '-c:v', 'copy', str(silent)],
                   check=True, capture_output=True)
    row = dict(id='calibration', speaker='s2', split='calibration', video=str(silent),
               text=' '.join(span['text'] for span in reference))
    process, _, output = align(tmp_path, model, [row], 'no_audio', check=False)
    assert process.returncode != 0 and not (output / 'manifest.jsonl').exists()
    process, _, output = align(tmp_path, model, [dict(row, split='test')], 'query_only', check=False)
    assert process.returncode != 0 and not (output / 'manifest.jsonl').exists()
