"""A misspelled or absent query partition must never yield a successful score."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest


PROJECT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('entrypoint', ['predict', 'evaluate'])
def test_empty_requested_partition_fails_without_success_artifacts(tmp_path, entrypoint):
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text(json.dumps({
        'id': 'development/example', 'speaker': 'development', 'split': 'validation',
        'features': str(tmp_path / 'unselected_motion.npz'), 'text': 'hello',
    }) + '\n', encoding='utf-8')
    output = tmp_path / ('prediction_output' if entrypoint == 'predict' else 'metrics.json')
    command = [sys.executable, str(PROJECT / 'scripts' / f'{entrypoint}.py'),
               '--manifest', str(manifest), '--split', 'test', '--output', str(output)]
    if entrypoint == 'predict':
        command += ['--checkpoint', str(PROJECT / 'checkpoints' / 'phoneme_adaptable_base.pt')]
        success_artifacts = [output / name for name in
                             ('predictions.jsonl', 'blind_payloads.jsonl', 'run.json')]
    else:
        predictions = tmp_path / 'empty_predictions.jsonl'
        predictions.write_text('', encoding='utf-8')
        command += ['--predictions', str(predictions)]
        success_artifacts = [output]
    environment = dict(os.environ, PYTHONPATH=str(PROJECT / 'src'),
                       OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    result = subprocess.run(command, cwd=PROJECT, env=environment, text=True,
                            capture_output=True, timeout=30)

    assert result.returncode != 0, (result.stdout, result.stderr)
    diagnostic = (result.stdout + result.stderr).lower()
    assert 'test' in diagnostic
    assert re.search(r'\b(no|empty|zero)\b', diagnostic), diagnostic
    assert re.search(r'\b(records?|samples?|partition|split)\b', diagnostic), diagnostic
    assert not any(path.exists() for path in success_artifacts)
