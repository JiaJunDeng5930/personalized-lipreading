"""Real-recording CLI tests for calibration-aware base learning."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from test_ipa_cli import (contains_pinyin_field, read_rows, run_cli,
                          successful_cli, write_rows)


@pytest.fixture(scope='module')
def recording_case(tmp_path_factory):
    manifest = os.environ.get('LIP3D_IPA_REAL_MANIFEST')
    # DEFENSE: source releases exclude the separately licensed recordings;
    # actual end-to-end acceptance requires an explicitly supplied real fixture.
    if not manifest:
        pytest.skip('Set LIP3D_IPA_REAL_MANIFEST to real source/calibration/query recordings')
    rows = read_rows(Path(manifest))
    source = [row for row in rows if row['split'] == 'train']
    calibration = [row for row in rows if row['split'] == 'calibration']
    query = [row for row in rows if row['split'] not in {'train', 'calibration'}]
    assert len({row['speaker'] for row in source}) >= 2
    assert len({row['speaker'] for row in calibration}) == 1
    assert query and calibration
    directory = tmp_path_factory.mktemp('ipa-meta-real')
    source_manifest = write_rows(directory / 'source.jsonl', source)
    calibration_manifest = write_rows(directory / 'calibration.jsonl', calibration)
    query_manifest = write_rows(directory / 'query.jsonl', [
        {key: row[key] for key in ('id', 'features')} for row in query])
    initial = directory / 'initial'
    successful_cli('mandarin.py', '--threads', '1', 'train', '--unit', 'ipa',
                   '--architecture', 'temporal', '--source-normalization', 'speaker',
                   '--manifest', source_manifest, '--output', initial,
                   '--steps', '0', '--width', '16', '--layers', '1', '--no-augment')
    return dict(directory=directory, source=source, calibration=calibration, query=query,
                source_manifest=source_manifest, calibration_manifest=calibration_manifest,
                query_manifest=query_manifest, initial=initial / 'checkpoint.pt')


def meta_train(case, output, manifest=None, budget=9):
    successful_cli('phone_meta.py', '--threads', '1', 'train',
                   '--manifest', manifest or case['source_manifest'],
                   '--initialize', case['initial'], '--output', output,
                   '--method', 'first-order-maml', '--episodes', '2',
                   '--budget-seconds', budget, '--prompt-overhead-seconds', '1',
                   '--query-size', '1', '--inner-steps', '2', '--inner-batch-size', '1',
                   '--inner-lr', '.001', '--lr', '.0003', '--inner-trainable', 'all',
                   '--seed', '6143', '--no-augment')


@pytest.fixture(scope='module')
def learned_case(recording_case):
    case = recording_case
    output = case['directory'] / 'meta'
    meta_train(case, output)
    return dict(case, learned=output)


def raw_motion(row):
    with np.load(row['features'], allow_pickle=False) as values:
        assert np.allclose(np.diff(values['timestamps']), .04, atol=1e-6)
        return np.concatenate([values['expression'], values['pose'][:, 3:]], axis=1)


def test_episode_uses_disjoint_readings_and_support_statistics(learned_case):
    case = learned_case
    source = {row['id']: row for row in case['source']}
    episodes = read_rows(case['learned'] / 'episodes.jsonl')
    assert len(episodes) == 2
    for episode in episodes:
        support, query = episode['support_ids'], episode['query_ids']
        assert support and query
        assert set(support).isdisjoint(query)
        assert set(support + query) <= set(source)
        assert {source[key]['speaker'] for key in support + query} == {episode['speaker']}
        frames = np.concatenate([raw_motion(source[key]) for key in support]).astype(np.float64)
        np.testing.assert_allclose(episode['support_mean'], frames.mean(0), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(episode['support_std'], np.maximum(frames.std(0), 1e-4),
                                   atol=1e-6, rtol=1e-6)
        assert episode['support_frames'] == len(frames)
        assert episode['support_prompt_seconds'] == len(support)
        assert episode['support_charged_seconds'] == pytest.approx(
            episode['support_recorded_seconds'] + len(support))
        assert episode['support_charged_seconds'] <= 9
        assert len(episode['inner_losses']) == 2
        assert episode['query_gradient_norm'] > 0
        assert any(value > 0 for value in episode['inner_update_norms'].values())
        assert any(value > 0 for value in episode['base_update_norms'].values())
        for result in (episode['query_before'], episode['query_after']):
            assert result['reference_phones'] > 0
            assert np.isfinite(result['ctc_nll_per_phone'])
            assert result['phone_error_rate'] == pytest.approx(
                result['phone_errors'] / result['reference_phones'])


def test_personal_prediction_ignores_reference_fields_and_honors_budget(learned_case):
    case = learned_case
    personal = case['directory'] / 'personal'
    successful_cli('phone_meta.py', '--threads', '1', 'adapt',
                   '--manifest', case['calibration_manifest'],
                   '--initialize', case['learned'] / 'checkpoint.pt', '--output', personal)
    clean = case['directory'] / 'clean'
    poisoned = case['directory'] / 'poisoned'
    extra = write_rows(case['directory'] / 'poisoned-query.jsonl', [
        dict(row, text='this is deliberately not the recording',
             audio='/nonexistent/forbidden-query-audio.wav',
             syllable_spans=[{'start': -100, 'end': -99, 'text': '假'}])
        for row in read_rows(case['query_manifest'])])
    for manifest, output in ((case['query_manifest'], clean), (extra, poisoned)):
        successful_cli('mandarin.py', '--threads', '1', 'predict', '--manifest', manifest,
                       '--checkpoint', personal / 'checkpoint.pt', '--output', output,
                       '--beam', '8', '--top-n', '2')
    predictions = read_rows(clean / 'predictions.jsonl')
    assert {row['id'] for row in predictions} == {row['id'] for row in case['query']}
    assert not contains_pinyin_field(predictions)
    for prediction in predictions:
        posterior = prediction['posterior']
        with np.load(clean / posterior, allow_pickle=False) as a, \
                np.load(poisoned / posterior, allow_pickle=False) as b:
            assert a.files == b.files
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])
            assert np.isfinite(a['log_probs']).all()
        payload = json.loads((clean / prediction['blind_payload']).read_text())
        assert payload['unit'] == 'ipa'
        assert not contains_pinyin_field(payload)
        assert all('ipa' in candidate and 'tokens' in candidate for candidate in payload['candidates'])
    rejected = case['directory'] / 'overbudget'
    result = run_cli('phone_meta.py', '--threads', '1', 'adapt',
                     '--manifest', case['calibration_manifest'],
                     '--initialize', case['learned'] / 'checkpoint.pt',
                     '--output', rejected, '--budget-seconds', '1')
    assert result.returncode != 0
    assert not (rejected / 'checkpoint.pt').exists()


def test_query_labels_affect_outer_learning_without_changing_support_update(learned_case):
    case = learned_case
    before = read_rows(case['learned'] / 'episodes.jsonl')[0]
    changed_ids = set(before['query_ids'])
    counterfactual = write_rows(case['directory'] / 'changed-query-label.jsonl', [
        dict(row, text='八怕七') if row['id'] in changed_ids else row for row in case['source']])
    alternate = case['directory'] / 'alternate-meta'
    meta_train(case, alternate, counterfactual)
    after = read_rows(alternate / 'episodes.jsonl')[0]
    assert after['support_ids'] == before['support_ids']
    assert after['query_ids'] == before['query_ids']
    np.testing.assert_array_equal(after['inner_losses'], before['inner_losses'])
    assert after['query_after']['ctc_nll_per_phone'] != before['query_after']['ctc_nll_per_phone']
    outputs = []
    for checkpoint, name in ((case['learned'] / 'checkpoint.pt', 'outer-original'),
                             (alternate / 'checkpoint.pt', 'outer-counterfactual')):
        output = case['directory'] / name
        successful_cli('mandarin.py', '--threads', '1', 'predict',
                       '--manifest', case['query_manifest'], '--checkpoint', checkpoint,
                       '--output', output, '--beam', '8', '--top-n', '2')
        prediction = read_rows(output / 'predictions.jsonl')[0]
        with np.load(output / prediction['posterior'], allow_pickle=False) as values:
            outputs.append(values['log_probs'].copy())
    assert not np.array_equal(outputs[0], outputs[1])
