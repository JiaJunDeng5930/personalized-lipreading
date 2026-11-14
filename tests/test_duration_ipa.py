from itertools import product
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from lip3d.common import write_jsonl
from lip3d.duration_graph import DurationGraph, ScoreTables, rendered_acceptor, sequence_acceptor, timeline


SYMBOLS = ('pʰ', 'a˧˥', 'pʰa˧˥')


def test_reference_mass_agrees_with_direct_span_enumeration():
    clock, source = timeline([.04, 0., .04, .30], 0., .34, .08)
    assert sum(source >= 0) == 3
    assert max(np.diff(clock)) <= .08
    assert source[np.where(clock == .04)[0][0]] == 0
    clock = np.array([0., .03, .13, .19])
    torch.manual_seed(23)
    steps, units, phases, limit = len(clock) - 1, len(SYMBOLS), 2, .09
    shapes = ((steps,), (steps + 1, units), (steps + 1, units), (steps, phases + 1, units),
              (phases + 1, units), (units,))
    scores = ScoreTables(*(torch.randn(shape, dtype=torch.float64, requires_grad=True) for shape in shapes))
    graph = DurationGraph(clock, SYMBOLS, scores, limit, max_emissions=2)
    # Explicitly enumerate complete sequences by spans, without a merged open state.
    def paths(t=0, count=0, sequence=(), weight=0.):
        if t == steps:
            yield sequence, weight
        else:
            yield from paths(t + 1, 0, sequence, weight + scores.skip[t].item())
        for unit, end in product(range(units), range(t, steps + 1)):
            if end == t and count == 2:
                continue
            age = clock[end] - clock[t]
            phase = min(age / limit, 1.) * phases
            duration = np.interp(phase, np.arange(phases + 1), scores.duration[:, unit].detach().numpy())
            evidence = sum(scores.hold[i, min(int((clock[i] - clock[t]) / limit * phases), phases), unit].item()
                           for i in range(t, end))
            total = (weight + scores.start[t, unit].item() + scores.end[end, unit].item()
                     + duration + max(0., age - limit) * scores.tail[unit].item() + evidence)
            yield from paths(end, count + 1 if end == t else 1, sequence + (unit,), total)

    by_sequence = {}
    for seq, weight in paths():
        by_sequence[seq] = np.logaddexp(by_sequence.get(seq, -np.inf), weight)
    assert graph.path_weights().item() == pytest.approx(np.logaddexp.reduce(list(by_sequence.values())))
    # The rendered form can be one nucleus/segment unit or two distinct units.
    acceptor = rendered_acceptor('pʰa˧˥', SYMBOLS)
    expected = np.logaddexp(by_sequence[(0, 1)], by_sequence[(2,)])
    assert graph.path_weights(acceptor).item() == pytest.approx(expected)
    reference = sequence_acceptor(([(0,), (1, 2)], [(0,), (1,)], []), units)
    expected = np.logaddexp.reduce([by_sequence[()], by_sequence[(0, 1)], by_sequence[(0, 2)]])
    actual = graph.path_weights(reference)
    assert actual.item() == pytest.approx(expected)
    unaccelerated = graph.path_weights(reference, chunk_size=1)
    tensors = tuple(vars(scores).values())
    for a, b in zip(torch.autograd.grad(actual, tensors), torch.autograd.grad(unaccelerated, tensors)):
        torch.testing.assert_close(a, b, atol=1.e-9, rtol=1.e-9)


def test_cli_trains_adapts_and_scores_unlabeled_observations(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cli = [sys.executable, str(root / 'scripts/duration_ipa.py'), '--threads', '1']

    def call(*args):
        import os
        result = subprocess.run([*cli, *map(str, args)], capture_output=True, text=True, check=True,
                                env=dict(os.environ, PYTHONPATH=str(root / 'src')))
        return json.loads(result.stdout.splitlines()[-1])

    rng = np.random.default_rng(83)
    observations = tmp_path / 'frames.npz'
    np.savez(observations, appearance=rng.normal(size=(4, 3)), geometry=rng.normal(size=(4, 2)),
             timestamps=[0., .04, .14, .18], start=0., end=.22,
             appearance_valid=[True, True, False, True], geometry_valid=[False, True, True, False])
    inventory = tmp_path / 'symbols.json'
    inventory.write_text(json.dumps(SYMBOLS), encoding='utf-8')
    train = tmp_path / 'train.jsonl'
    known = tmp_path / 'known.jsonl'
    query = tmp_path / 'query.jsonl'
    write_jsonl(train, [dict(id='source', speaker='train', observations=str(observations), ipa=['a˧˥'])])
    write_jsonl(known, [dict(id='known', speaker='test', observations=str(observations),
                            ipa_variants=[['pʰ', ['a˧˥', 'pʰa˧˥']], ['pʰ', 'a˧˥']])])
    write_jsonl(query, [dict(id='query', speaker='test', observations=str(observations)),
                        dict(id='missing', speaker='test', status='failed', error='camera unavailable')])
    base = tmp_path / 'base.pt'
    personal = tmp_path / 'personal.pt'
    assert call('train', '--manifest', train, '--inventory', inventory, '--output', base,
                '--epochs', 1, '--hold-context', .12)['updates'] == 1
    assert call('adapt', '--manifest', known, '--initialize', base, '--output', personal,
                '--epochs', 1)['speaker'] == 'test'
    out = tmp_path / 'predictions'
    assert call('predict', '--manifest', query, '--checkpoint', personal, '--output', out,
                '--beam', 12, '--top', 3, '--block-size', 1) == dict(recordings=2, failed=1)
    predicted, failed = map(json.loads, (out / 'predictions.jsonl').read_text().splitlines())
    candidate = predicted['candidates'][0]
    scored = call('score', '--path', predicted['graph'], '--units', *candidate['ipa'])
    assert scored['log_probability'] == pytest.approx(candidate['log_probability'])
    assert (sum(math.exp(item['log_probability']) for item in predicted['candidates'])
            + predicted['omitted_probability']) == pytest.approx(1.)
    assert failed == dict(id='missing', status='failed', error='camera unavailable')
    requests, mapping = tmp_path / 'requests.jsonl', tmp_path / 'mapping.json'
    assert call('text_requests', '--predictions', out / 'predictions.jsonl', '--output', requests,
                '--id-map', mapping) == dict(recordings=2, requests=1)
    request = json.loads(requests.read_text())
    evidence = json.loads(request['messages'][1]['content'])
    assert set(evidence) == {'id', 'candidates', 'omitted_probability'}
    assert evidence['id'] == 'ipa-0001'
    assert json.loads(mapping.read_text()) == {'ipa-0001': 'query', 'ipa-0002': 'missing'}
