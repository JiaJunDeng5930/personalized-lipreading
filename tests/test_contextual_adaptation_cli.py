"""One reading session remains isolated from query data across both training stages."""
import json

import numpy as np
import pytest

from test_adaptation_cli import calibration_recordings, infer
from test_public_cli import RECOGNIZER, run_command, write_jsonl


def test_contextual_calibration_reuses_one_budget_and_ignores_queries(
        tmp_path, calibration_recordings):
    recorded_seconds = 0
    for recording in calibration_recordings:
        with np.load(recording['features']) as motion:
            times = motion['timestamps']
            recorded_seconds += times[-1] - times[0] + np.median(np.diff(times))
    budget = recorded_seconds + len(calibration_recordings)
    probabilities = []
    for index in range(2):
        query = dict(calibration_recordings[0], id='unreadable-query', split='test',
                     text=f'query text must never be read {index}',
                     features=str(tmp_path / f'missing_query_{index}.npz'))
        manifest = tmp_path / f'manifest_{index}.jsonl'
        write_jsonl(manifest, [*calibration_recordings, query])
        output = tmp_path / f'adapted_{index}'
        run_command('scripts/adapt_contextual.py', '--checkpoint', RECOGNIZER,
                    '--manifest', manifest, '--output', output,
                    '--word-steps', '1', '--sentence-steps', '1',
                    '--budget-seconds', str(budget), '--prompt-overhead-seconds', '1',
                    '--no-augment', '--threads', '1', '--device', 'cpu')
        report = json.loads((output / 'adaptation.json').read_text())
        assert report['recordings'] == 2
        assert report['recorded_seconds'] == pytest.approx(recorded_seconds)
        assert report['total_calibration_seconds'] == pytest.approx(budget)
        assert report['updates'] == 2
        assert [(stage['name'], stage['updates']) for stage in report['stages']] == [
            ('word_ctc', 1), ('sentence_ctc', 1)]
        probabilities.append(infer(output / 'adapted.pt',
                                   calibration_recordings[0]['features'],
                                   tmp_path / f'inference_{index}'))
    np.testing.assert_array_equal(*probabilities)
