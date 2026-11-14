"""Local 3D-motion densities with CTC latent alignment and MAP speaker adaptation."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time

import numpy as np
import torch

from .common import read_jsonl, save_json, write_jsonl
from .ctc import collapse, prefix_beam_search, sequence_logprob
from .ipa_evidence import ipa_evidence_payload
from .mandarin import pronunciation, pronunciation_tokens, text_tokens
from .mandarin_training import load_observation
from .metrics import corpus_metric
from .phone_units import phone_symbols


@dataclass(frozen=True)
class DensityConfig:
    rank: int = 24
    components: int = 2
    window: int = 2
    iterations: int = 8
    relevance: float = 12.0
    covariance_prior: float = .15


def _statistics(items):
    observations = np.concatenate([item['raw'] for item in items])
    return dict(mean=torch.from_numpy(observations.mean(0)),
                std=torch.from_numpy(observations.std(0) + 1e-4))


def _descriptor(raw, stats, window, encoder=None):
    motion = (torch.as_tensor(raw, dtype=torch.float64) - stats['mean']) / stats['std']
    if encoder is not None:
        delta = torch.cat([torch.zeros_like(motion[:1]), motion[1:]-motion[:-1]])
        motion = torch.nn.functional.linear(torch.cat([motion, delta], -1),
            encoder['linear_weight'], encoder['linear_bias'])
        motion = torch.nn.functional.gelu(torch.nn.functional.layer_norm(motion,
            (motion.shape[-1],), encoder['norm_weight'], encoder['norm_bias']))
    indices = torch.arange(len(motion))
    return torch.cat([motion[(indices + shift).clamp(0, len(motion)-1)]
                      for shift in (-window, 0, window)], -1)


def _items(manifest, labeled=True):
    alphabet = phone_symbols()
    lookup = {phone: i for i, phone in enumerate(alphabet)}
    result = []
    for row in read_jsonl(manifest):
        if 'mouth_features' in row:
            with np.load(row['mouth_features']) as motion:
                raw = motion['points'].reshape(len(motion['points']), -1)
                times = motion['timestamps']
                geometry = dict(representation=str(motion['representation']), dimension=raw.shape[-1])
        else:
            raw, times, geometry = load_observation(row)
        item = dict(row=row, raw=raw, times=times, geometry=geometry)
        if labeled:
            reading = pronunciation(row['text'])
            item['target'] = torch.tensor([lookup[p] for p in pronunciation_tokens(reading, 'ipa')])
            item['reading'] = reading
        result.append(item)
    return result


def _initial_alignment(item, alphabet):
    """Interpolate inside known syllables only to seed EM, never as phone truth."""
    lookup = {phone: i for i, phone in enumerate(alphabet)}
    times = torch.as_tensor(item['times'])
    weights = torch.zeros((len(times), len(alphabet)), dtype=torch.float64)
    weights[:, 0] = .2
    for span in item['row']['syllable_spans']:
        reading = item['reading'][span['char_start']:span['char_end']]
        phones = pronunciation_tokens(reading, 'ipa')
        length = (span['end'] - span['start']) / len(phones)
        for index, phone in enumerate(phones):
            center = span['start'] + (index + .5) * length
            width = length / 2 + .04
            weights[:, lookup[phone]] += torch.exp(-.5 * ((times-center)/width).square())
    return weights / weights.sum(-1, keepdim=True)


def _component_scores(x, model):
    means, variance = model['means'], model['variance']
    squared = (x[:, None, None] - means).square() / variance
    return -.5 * (squared.sum(-1) + variance.log().sum() + x.shape[-1]*math.log(2*math.pi))


def _emissions(x, model):
    components = _component_scores(x, model) + model['mixture'].log()
    return torch.logsumexp(components, -1), components.softmax(-1)


def _occupancy(log_likelihood, target, teacher=None):
    log_probs = log_likelihood.log_softmax(-1).detach().requires_grad_(teacher is None)
    loss = torch.nn.functional.ctc_loss(log_probs[:, None], target,
        torch.tensor([len(log_probs)]), torch.tensor([len(target)]),
        reduction='sum', zero_infinity=False)
    # PyTorch's CTC derivative is p(frame class) minus its transcript-conditioned
    # alignment occupancy. Reusing it avoids a second forward/backward engine.
    if teacher is None:
        derivative, = torch.autograd.grad(loss, log_probs)
        occupancy = (log_probs.exp() - derivative).detach()
    else:
        occupancy = teacher
    return occupancy, float(loss.detach())


def _update(items, model, prior, relevance, covariance_prior, learn_variance):
    counts = torch.zeros_like(model['mixture'])
    first = torch.zeros_like(model['means'])
    second = torch.zeros_like(first)
    nll = 0.
    for item in items:
        x = item['x']
        likelihood, components = _emissions(x, model)
        phone_weights, loss = _occupancy(likelihood, item['target'], item.get('occupancy'))
        responsibility = phone_weights[:, :, None] * components
        counts += responsibility.sum(0)
        first += torch.einsum('tck,td->ckd', responsibility, x)
        second += torch.einsum('tck,td->ckd', responsibility, x.square())
        nll += loss
    means = (first + relevance*prior['means']) / (counts[:, :, None] + relevance)
    model['means'] = means
    model['mixture'] = (counts + relevance*prior['mixture']) / (
        counts.sum(-1, keepdim=True) + relevance)
    if learn_variance:
        residual = (second - 2*means*first + counts[:, :, None]*means.square()).sum((0, 1))
        model['variance'] = residual / counts.sum() + covariance_prior
    return dict(nll_per_phone=nll/sum(len(item['target']) for item in items),
                mean_frame_occupancy=counts.sum(-1).tolist())


def _attach_alignment(items, alignment_cache):
    if alignment_cache is not None:
        cached = torch.load(alignment_cache, map_location='cpu', weights_only=True)
        by_id = {item['id']: item['occupancy'].double() for item in cached['items']}
        for item in items:
            item['occupancy'] = by_id[item['row']['id']]


def train(manifest, output, config=DensityConfig(), motion_encoder=None, alignment_cache=None):
    started = time.perf_counter()
    items = _items(manifest)
    _attach_alignment(items, alignment_cache)
    encoder = None
    if motion_encoder is not None:
        source = torch.load(motion_encoder, map_location='cpu', weights_only=True)['model']
        encoder = {name: source[key].double() for name, key in (
            ('linear_weight', 'project.0.weight'), ('linear_bias', 'project.0.bias'),
            ('norm_weight', 'project.1.weight'), ('norm_bias', 'project.1.bias'))}
    groups = defaultdict(list)
    for item in items:
        groups[item['row']['speaker']].append(item)
    stats = {speaker: _statistics(group) for speaker, group in groups.items()}
    descriptors = [_descriptor(item['raw'], stats[item['row']['speaker']], config.window, encoder)
                   for item in items]
    pooled = torch.cat(descriptors)
    center = pooled.mean(0)
    covariance = (pooled-center).T @ (pooled-center) / len(pooled)
    values, vectors = torch.linalg.eigh(covariance)
    projection = vectors[:, -config.rank:] / (values[-config.rank:] + .1).sqrt()
    alphabet = phone_symbols()
    counts = torch.zeros(len(alphabet), dtype=torch.float64)
    first = torch.zeros((len(alphabet), config.rank), dtype=torch.float64)
    for item, descriptor in zip(items, descriptors):
        item['x'] = (descriptor-center) @ projection
        weights = (item['occupancy'] if 'occupancy' in item else _initial_alignment(item, alphabet))
        counts += weights.sum(0)
        first += weights.T @ item['x']
    means = (first/(counts[:, None]+config.relevance))[:, None].repeat(1, config.components, 1)
    means[:, :, -1] += torch.linspace(-.3, .3, config.components)
    model = dict(means=means, variance=torch.ones(config.rank, dtype=torch.float64),
                 mixture=torch.full((len(alphabet), config.components), 1/config.components, dtype=torch.float64))
    prior = {key: value.clone() for key, value in model.items()}
    trace = []
    for iteration in range(config.iterations):
        record = _update(items, model, prior, config.relevance,
                         config.covariance_prior, learn_variance=True)
        trace.append(dict(iteration=iteration+1, **record))
        print(dict(iteration=iteration+1, nll_per_phone=record['nll_per_phone']), flush=True)
    state = dict(schema='lip3d.generative-ipa.v1', config=asdict(config), symbols=alphabet,
        center=center, projection=projection, model=model, stats=_statistics(items),
        geometry=items[0]['geometry'], training_ids=[item['row']['id'] for item in items],
        source_speakers=sorted(groups), motion_encoder=encoder,
        input_frames=2*config.window+1+int(encoder is not None),
        semantics='Local Gaussian observation densities, equal phone reference weights, no learned phoneme transitions')
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    torch.save(state, out/'checkpoint.pt')
    save_json(out/'run.json', dict(records=len(items), speakers=sorted(groups),
        seconds=time.perf_counter()-started, trace=trace, config=asdict(config)))
    return state


def adapt(manifest, base, output, iterations=6, relevance=24., alignment_cache=None):
    started = time.perf_counter()
    state = torch.load(base, map_location='cpu', weights_only=True)
    items = _items(manifest)
    _attach_alignment(items, alignment_cache)
    stats = _statistics(items)
    for item in items:
        descriptor = _descriptor(item['raw'], stats, state['config']['window'], state['motion_encoder'])
        item['x'] = (descriptor-state['center']) @ state['projection']
    prior = {key: value.clone() for key, value in state['model'].items()}
    trace = []
    for iteration in range(iterations):
        record = _update(items, state['model'], prior, relevance,
                         state['config']['covariance_prior'], learn_variance=False)
        trace.append(dict(iteration=iteration+1, **record))
        print(dict(iteration=iteration+1, nll_per_phone=record['nll_per_phone']), flush=True)
    state.update(stats=stats, calibration_ids=[item['row']['id'] for item in items])
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    torch.save(state, out/'checkpoint.pt')
    save_json(out/'run.json', dict(records=len(items),
        charged_seconds=sum(item['row']['duration_seconds']+1 for item in items),
        seconds=time.perf_counter()-started, iterations=iterations, relevance=relevance, trace=trace))
    return state


def predict(manifest, checkpoint, output, beam=8):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    out = Path(output); (out/'posteriors').mkdir(parents=True, exist_ok=True)
    items = _items(manifest, labeled=False)
    predictions = []
    for index, item in enumerate(items):
        descriptor = _descriptor(item['raw'], state['stats'], state['config']['window'], state['motion_encoder'])
        x = (descriptor-state['center']) @ state['projection']
        likelihood, _ = _emissions(x, state['model'])
        log_probs = likelihood.log_softmax(-1).numpy()
        hypotheses = prefix_beam_search(log_probs, beam, 3)
        alphabet = state['symbols']
        tokens = [alphabet[i] for i in hypotheses[0].tokens]
        greedy = [alphabet[i] for i in collapse(log_probs.argmax(-1))]
        name = f'{index:03d}'
        np.savez_compressed(out/'posteriors'/f'{name}.npz',
            log_probs=log_probs, log_likelihoods=likelihood.numpy(),
            symbols=np.asarray(alphabet), timestamps=item['times'])
        payload = ipa_evidence_payload(log_probs, alphabet, item['times'], f'query-{name}')
        payload['probability_semantics'] = (
            'Normalized local Gaussian observation densities under equal class reference weights; '
            'no learned phone-transition or word model. CTC is an alignment model; '
            'overlapping motion descriptors retain its conditional-independence approximation.')
        payload['candidates'] = [dict(tokens=[alphabet[i] for i in h.tokens],
            ipa=' '.join(alphabet[i] for i in h.tokens), log_probability=h.log_probability)
            for h in hypotheses]
        save_json(out/'blind_payloads'/f'{name}.json', payload)
        predictions.append(dict(id=item['row']['id'], unit='ipa', tokens=tokens,
            greedy_tokens=greedy, ipa=' '.join(tokens), posterior=f'posteriors/{name}.npz',
            blind_payload=f'blind_payloads/{name}.json'))
    write_jsonl(out/'predictions.jsonl', predictions)
    return dict(records=len(predictions))


def score(manifest, prediction, output):
    prediction = Path(prediction)
    rows = {row['id']: row for row in read_jsonl(prediction/'predictions.jsonl')}
    pairs, greedy_pairs, scores = [], [], []
    for row in read_jsonl(manifest):
        target = text_tokens(row['text'], 'ipa')
        result = rows[row['id']]
        pairs.append((target, result['tokens']))
        greedy_pairs.append((target, result['greedy_tokens']))
        with np.load(prediction/result['posterior']) as data:
            alphabet = data['symbols'].tolist()
            value = sequence_logprob(data['log_probs'], [alphabet.index(p) for p in target])
        scores.append(dict(id=row['id'], reference_phones=len(target), nll=-value))
    report = dict(phone_error=corpus_metric(pairs), greedy_phone_error=corpus_metric(greedy_pairs),
        nll_per_phone=sum(row['nll'] for row in scores)/sum(row['reference_phones'] for row in scores),
        records=scores)
    save_json(output, report)
    return {key: value for key, value in report.items() if key!='records'}
