from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lip3d import cnvsrc_ipa, ipa_component_workflow
from lip3d.cnvsrc_ipa_weights import _pack_forward, PackedWeights
from lip3d.common import read_jsonl, write_jsonl


def test_imports_prefixed_public_checkpoint_one_tensor_at_a_time(tmp_path):
    values = torch.linspace(-.75, 2., 512 * 12).view(512, 12)
    values[4] = 0.
    original = tmp_path / 'official.pth'
    pack = tmp_path / 'forward.npz'
    name = 'encoder.encoders.0.test.weight'
    torch.save({'state_dict': {'model.' + name: values, 'model.unused.weight': values}}, original)
    _pack_forward(original, pack)
    with np.load(pack, allow_pickle=False) as data:
        assert set(data.files) == {name, name + '.scale'}
        decoded = PackedWeights(data).take('encoder.encoders.0.')['test.weight']
        assert np.all(np.abs(decoded - values.numpy()) <= data[name + '.scale'][:, None] * .501)
        np.testing.assert_array_equal(decoded[4], 0.)


def test_independent_camera_recovers_failed_views_and_replays_the_same_evidence(tmp_path, monkeypatch):
    primary = SimpleNamespace(known=set(), speaker='one', identity={'model': 'base'},
                              inventory=SimpleNamespace(groups=(('a',),)))
    monkeypatch.setattr(ipa_component_workflow, 'ComponentModel', lambda *a, **kw: primary)
    sample = (np.ones((3, 4), dtype='f'), np.ones(3, dtype=bool), np.arange(3) * .04)
    hypothesis = dict(ipa=['a'], log_probability=-.25)
    posterior = SimpleNamespace(candidates=lambda *a: [hypothesis], sequence_log_probability=lambda _: -.25)

    def readout(model, personal):
        return SimpleNamespace(speaker='one', known={'enrolled'}, inventory=primary.inventory,
                               identity={'model': model, 'personal': personal}, decoder=SimpleNamespace(width=4),
                               observe=lambda _: sample, distribution=lambda *a: posterior)

    monkeypatch.setattr(cnvsrc_ipa, 'CNVSRCReadout', readout)
    native, independent = tmp_path / 'native.jsonl', tmp_path / 'independent.jsonl'
    digest = '8' * 64
    row = dict(id='video', speaker='one', video_sha256=digest)
    write_jsonl(native, [dict(row, status='failed')])
    write_jsonl(independent, [dict(row, status='ok')])
    args = dict(manifest=native, alternate_manifest=native, backbone='', model='base', output=tmp_path,
                cnvsrc_model='secondary', cnvsrc_personal='enrollment', cnvsrc_manifest=independent)
    assert ipa_component_workflow.predict(**args)['failed'] == 0
    result = read_jsonl(tmp_path / 'predictions.jsonl')[0]
    assert result['primary_status'] == result['alternate_status'] == 'failed'
    assert result['cnvsrc_status'] == 'ok' and result['candidates'][0] == hypothesis
    score = dict(posterior=result['posterior'], backbone='', model='base', units=['a'], cnvsrc_model='secondary')
    assert ipa_component_workflow.score(**score, cnvsrc_personal='enrollment') == hypothesis
    with pytest.raises(ValueError, match='CNVSRC checkpoints differ'):
        ipa_component_workflow.score(**score, cnvsrc_personal='different')
    write_jsonl(independent, [dict(row, video_sha256='1' * 64)])
    assert ipa_component_workflow.predict(**args)['failed'] == 1
    assert 'same raw recording' in read_jsonl(tmp_path / 'predictions.jsonl')[0]['error']
    write_jsonl(independent, [dict(row, status='failed')])
    assert ipa_component_workflow.predict(**args)['failed'] == 1
    assert 'All visual observations failed' in read_jsonl(tmp_path / 'predictions.jsonl')[0]['error']
