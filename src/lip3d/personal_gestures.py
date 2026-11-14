"""Learn asynchronous visible articulation after a short personal reading.

Adjacent IPA segments can sustain one visible gesture. The training labels
anchor physical states near estimated phone times without requiring a new
gesture boundary for every phone. One speaker vector controls every stream.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .common import read_jsonl, save_json, seed_all, write_jsonl
from .data import load_motion
from .mandarin import text_tokens
from .metrics import corpus_metric
from .model import TemporalBlock


STREAMS = ('contact', 'rounding')
STATES = (('open', 'bilabial', 'labiodental'), ('unrounded', 'rounded'))
VOWELS = {
    'a': 0, 'ɑ': 0, 'e': 0, 'ɛ': 0, 'i': 0, 'j': 0, 'ɨ': 0, 'ɪ': 0,
    'ɯ': 0, 'ɤ': 0, 'ə': 0, 'ɻ': 0,
    'o': 1, 'ɔ': 1, 'œ': 1, 'u': 1, 'w': 1, 'ʊ': 1, 'y': 1, 'ɥ': 1,
}


def gesture_codes(symbols):
    """-1 leaves a gesture unspecified during a consonant's articulation."""
    codes = torch.full((len(symbols), len(STREAMS)), -1, dtype=torch.long)
    for index, phone in enumerate(symbols):
        if phone in VOWELS:
            codes[index] = torch.tensor((0, VOWELS[phone]))
        elif phone in ('p', 'pʰ', 'm'):
            codes[index, 0] = 1
        elif phone == 'f':
            codes[index, 0] = 2
    return codes


def collapsed(values):
    values = values[values >= 0]
    return torch.unique_consecutive(values)


def gesture_targets(target, codes):
    return [collapsed(codes[target, stream]) for stream in range(len(STREAMS))]


def mouth_coordinates(path):
    with np.load(path, allow_pickle=False) as data:
        if 'coordinates' in data:
            return torch.from_numpy(data['coordinates']).float(), data['timestamps']
        points = torch.from_numpy(data['points']).float()
        index = {int(value): i for i, value in enumerate(data['landmark_indices'])}
        upper, lower = points[:, index[13]], points[:, index[14]]
        left, right = points[:, index[61]], points[:, index[291]]
        width = (right - left).norm(dim=-1)
        opening = (upper - lower).norm(dim=-1)
        protrusion = ((upper + lower - left - right) / 2)[:, 2]
        return torch.stack((width, opening, protrusion), -1), data['timestamps']


def readings(prepared, representation, coordinates_directory=None):
    state = torch.load(prepared, map_location='cpu', weights_only=True)
    items = state['items']
    codes = gesture_codes(state['symbols'])
    if representation == 'mouth':
        root = Path(coordinates_directory)
        # The saved mouth cache covers a declared subset of the source clips.
        # Its actual membership is retained in the checkpoint.
        items = [dict(item, raw=mouth_coordinates(root / (item['id'] + '.npz'))[0])
                 for item in items if (root / (item['id'] + '.npz')).exists()]
    for item in items:
        item['gestures'] = gesture_targets(item['target'], codes)
        item['anchors'] = []
        for stream in range(len(STREAMS)):
            labels = codes[item['target'], stream]
            selected = labels >= 0
            centers = item['token_centers_frames'][selected]
            distances = torch.arange(len(item['raw']))[None] - centers[:, None]
            # Audio centers locate supervision approximately. Integrating over
            # nearby video frames permits motion to precede acoustic emission;
            # sustaining the same gesture across several phones costs no edge.
            log_pool = (-.5 * (distances / 1.5).square()).log_softmax(-1)
            item['anchors'].append((log_pool, labels[selected]))
    return items, state['symbols']


def statistics(items):
    x = torch.cat([item['raw'] for item in items])
    # DEFENSE: a short external reading may leave a measured coordinate static;
    # its normalization must retain the assumed 0.001-coordinate noise scale.
    return dict(mean=x.mean(0), scale=(x.var(0, correction=0) + 1e-6).sqrt())


def features(raw, stats):
    x = (raw - stats['mean']) / stats['scale']
    return torch.cat((x, torch.diff(x, dim=0, prepend=x[:1])), -1)


def batch(items, stats):
    observations = [features(item['raw'], stats) for item in items]
    return (pad_sequence(observations, batch_first=True),
            torch.tensor([len(x) for x in observations]),
            [item['anchors'] for item in items])


@dataclass
class GestureConfig:
    input_dim: int
    width: int = 64
    speaker_dimension: int = 12
    blocks: int = 3


class PersonalGestures(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.project = nn.Sequential(nn.Linear(config.input_dim, config.width),
                                     nn.LayerNorm(config.width), nn.GELU())
        self.temporal = nn.ModuleList([TemporalBlock(config.width, 2 ** i, 0.)
                                      for i in range(config.blocks)])
        self.modulation = nn.Linear(config.speaker_dimension, 2 * config.width, bias=False)
        nn.init.normal_(self.modulation.weight, std=.1)
        self.heads = nn.ModuleList([nn.Linear(config.width, len(states)) for states in STATES])

    def forward(self, x, lengths, speaker):
        mask = torch.arange(x.shape[1])[None] < lengths[:, None]
        hidden = self.project(x).masked_fill(~mask[..., None], 0.)
        gain, shift = self.modulation(speaker).chunk(2)
        hidden = hidden * gain.exp() + shift
        for block in self.temporal:
            hidden = block(hidden, mask)
        return [head(hidden) for head in self.heads]


def objective(model, data, speaker):
    x, lengths, anchors = data
    losses = []
    for stream, logits in enumerate(model(x, lengths, speaker)):
        logp = logits.log_softmax(-1)
        target_counts = torch.bincount(torch.cat([a[stream][1] for a in anchors]),
                                      minlength=len(STATES[stream]))
        values, weights = [], []
        for row, length in enumerate(lengths):
            log_pool, target = anchors[row][stream]
            value = torch.logsumexp(logp[row, :length, target].T + log_pool, -1)
            # Indexing only labels actually present avoids both a frequency
            # prior and an invented observation for a missing rare gesture.
            weight = target_counts[target].float().reciprocal()
            values.append(-(value * weight).sum())
            weights.append(weight.sum())
        losses.append(torch.stack(values).sum() / torch.stack(weights).sum())
    return torch.stack(losses).mean()


def fit_speaker(model, data, steps, learning_rate, initial=None):
    speaker = (torch.zeros(model.config.speaker_dimension) if initial is None
               else initial.detach().clone()).requires_grad_()
    for _ in range(steps):
        loss = objective(model, data, speaker) + .02 * speaker.square().mean()
        gradient, = torch.autograd.grad(loss, speaker)
        # First-order meta-learning evaluates the query at the adapted vector.
        speaker = (speaker - learning_rate * gradient).detach().requires_grad_()
    return speaker


def select_episode(own, rng, budget_seconds):
    order = rng.permutation(len(own))
    query = [own[int(i)] for i in order[:2]]
    support, seconds = [], 0.
    for index in order[2:]:
        item = own[int(index)]
        if seconds + item['seconds'] + 1 <= budget_seconds:
            support.append(item)
            seconds += item['seconds'] + 1
    return support, query, seconds


def train(prepared, output, representation='flame', coordinates_directory=None,
          warmup=200, episodes=200, inner_steps=4, inner_rate=.5,
          budget_seconds=180., learning_rate=.001, seed=8513, blocks=3):
    seed_all(seed)
    started = time.perf_counter()
    rng = np.random.default_rng(seed)
    items, symbols = readings(prepared, representation, coordinates_directory)
    people = sorted({item['speaker'] for item in items})
    groups = {person: [item for item in items if item['speaker'] == person] for person in people}
    model = PersonalGestures(GestureConfig(items[0]['raw'].shape[-1] * 2, blocks=blocks))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    history = []
    for step in range(warmup + episodes):
        own = groups[people[int(rng.integers(len(people)))]]
        support, query, seconds = select_episode(own, rng, budget_seconds)
        stats = statistics(support)
        selected = [support[int(i)] for i in rng.choice(len(support), min(4, len(support)), replace=False)]
        support_data = batch(selected, stats)
        if step < warmup:
            speaker = torch.zeros(model.config.speaker_dimension)
            loss = objective(model, support_data, speaker)
        else:
            speaker = fit_speaker(model, support_data, inner_steps, inner_rate)
            loss = objective(model, batch(query, stats), speaker)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if step == 0 or (step + 1) % 25 == 0:
            row = dict(step=step + 1, stage='source' if step < warmup else 'post-adaptation-query',
                       loss=float(loss.detach()), support_seconds=seconds,
                       elapsed_seconds=time.perf_counter() - started)
            history.append(row)
            print(json.dumps(row), flush=True)
    model.eval()
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    state = dict(config=asdict(model.config), model=model.state_dict(), symbols=symbols,
                 representation=representation, source_ids=[item['id'] for item in items],
                 state_priors=[torch.full((len(states),), 1 / len(states)) for states in STATES],
                 adaptation_steps=inner_steps, adaptation_learning_rate=inner_rate,
                 gesture_states=STATES, budget_seconds=budget_seconds)
    torch.save(state, out / 'checkpoint.pt')
    write_jsonl(out / 'training.jsonl', history)
    result = dict(source_recordings=len(items), source_speakers=len(people),
                  training_seconds=time.perf_counter() - started,
                  parameters=sum(p.numel() for p in model.parameters()))
    save_json(out / 'run.json', result)
    return result


def load_model(checkpoint):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    model = PersonalGestures(GestureConfig(**state['config']))
    model.load_state_dict(state['model'])
    return state, model.eval()


def adapt(prepared, checkpoint, output, coordinates_directory=None, steps=None, learning_rate=None):
    started = time.perf_counter()
    state, model = load_model(checkpoint)
    items, _ = readings(prepared, state['representation'], coordinates_directory)
    stats = statistics(items)
    data = batch(items, stats)
    steps = state['adaptation_steps'] if steps is None else steps
    learning_rate = state['adaptation_learning_rate'] if learning_rate is None else learning_rate
    initial = torch.zeros(model.config.speaker_dimension)
    with torch.no_grad():
        before = float(objective(model, data, initial))
    speaker = fit_speaker(model, data, steps, learning_rate).detach()
    with torch.no_grad():
        after = float(objective(model, data, speaker))
    state.update(speaker=speaker, stats=stats, calibration_ids=[item['id'] for item in items],
                 calibration_seconds=sum(item['seconds'] + 1 for item in items),
                 phone_rate=sum(len(item['target']) for item in items) / sum(item['seconds'] for item in items))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output)
    result = dict(calibration_seconds=state['calibration_seconds'],
                  adaptation_seconds=time.perf_counter() - started,
                  steps=steps, learning_rate=learning_rate,
                  support_loss_before=before, support_loss_after=after,
                  speaker_norm=float(speaker.norm()))
    save_json(Path(output).with_suffix('.json'), result)
    return result


def phone_evidence(gesture_logp, state):
    codes = gesture_codes(state['symbols'])[1:]
    evidence = gesture_logp[0].new_zeros((len(gesture_logp[0]), len(codes)))
    for stream, (logp, prior) in enumerate(zip(gesture_logp, state['state_priors'])):
        likelihood = logp - prior.log()
        known = codes[:, stream] >= 0
        # The balanced gesture reference removes its class prior. Unspecified
        # gestures supply no preference between phonemes.
        evidence[:, known] += likelihood[:, codes[known, stream]]
    return evidence


def event_distribution(logits, count):
    edges = torch.linspace(0, len(logits), count + 1)
    frame = torch.arange(len(logits), dtype=edges.dtype)
    weights = (torch.minimum(edges[1:, None], frame + 1) -
               torch.maximum(edges[:-1, None], frame)).clamp_min(0)
    weights /= weights.sum(-1, keepdim=True)
    return (weights @ logits).softmax(-1), weights


@torch.no_grad()
def predict(manifest, checkpoint, output, coordinates_directory=None, neutral=False):
    state, model = load_model(checkpoint)
    speaker = torch.zeros_like(state['speaker']) if neutral else state['speaker']
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    symbols = state['symbols'][1:]
    predictions = []
    for row in read_jsonl(manifest):
        if state['representation'] == 'mouth':
            raw, timestamps = mouth_coordinates(Path(coordinates_directory) / (row['id'] + '.npz'))
        else:
            raw, timestamps = load_motion(row['features'])
            raw = torch.from_numpy(raw)
        x = features(raw, state['stats'])[None]
        streams = [value[0].log_softmax(-1) for value in model(x, torch.tensor([len(raw)]), speaker)]
        scores = phone_evidence(streams, state)
        # KNOWN LIMITATION: the gesture streams do not identify the number of
        # visually silent phone boundaries. Event displays use calibrated mean
        # speaking rate; full frame likelihoods and candidate scoring retain
        # the independent gesture trajectories without this display clock.
        count = round(len(raw) / 25. * state['phone_rate'])
        probability, pool = event_distribution(scores, count)
        times = pool @ torch.as_tensor(timestamps, dtype=pool.dtype)
        filename = row['id'] + '.npz'
        np.savez_compressed(out / filename, probabilities=probability.numpy(),
                            frame_phone_log_likelihood=scores.numpy(), symbols=np.asarray(symbols),
                            event_times=times.numpy(), timestamps=timestamps,
                            **{name: value.exp().numpy() for name, value in zip(STREAMS, streams)})
        predictions.append(dict(id=row['id'], posterior=filename,
            tokens=[symbols[int(i)] for i in probability.argmax(-1)],
            gestures={name: [STATES[j][int(i)] for i in torch.unique_consecutive(value.argmax(-1))]
                      for j, (name, value) in enumerate(zip(STREAMS, streams))},
            events=[dict(time_seconds=float(t), alternatives=[
                dict(ipa=symbols[int(i)], probability=float(p[i]))
                for i in p.argsort(descending=True)[:8]]) for t, p in zip(times, probability)]))
    write_jsonl(out / 'predictions.jsonl', predictions)
    return dict(recordings=len(predictions), personal_parameters=model.config.speaker_dimension)


def score_candidates(prediction_directory, candidates, output):
    predictions = {row['id']: row for row in read_jsonl(Path(prediction_directory) / 'predictions.jsonl')}
    rows = []
    for row in read_jsonl(candidates):
        with np.load(Path(prediction_directory) / predictions[row['id']]['posterior']) as data:
            symbols = ['<blank>'] + data['symbols'].tolist()
            codes = gesture_codes(symbols)
            lookup = {symbol: index for index, symbol in enumerate(symbols)}
            scores = []
            for candidate in row['candidates']:
                target = torch.tensor([lookup[p] for p in candidate['ipa']])
                total = 0.
                for name, labels in zip(STREAMS, gesture_targets(target, codes)):
                    logp = torch.from_numpy(data[name]).log()
                    logp += math.log(logp.shape[-1])
                    logp = torch.cat((torch.full_like(logp[:, :1], -10000.), logp), -1)
                    # A candidate containing no specified gesture in a stream
                    # places no constraint on that stream's observation.
                    if len(labels):
                        log_mass = -float(F.ctc_loss(logp[:, None], labels + 1,
                            torch.tensor([len(logp)]), torch.tensor([len(labels)]), reduction='sum'))
                        # Average over the same uniform duration reference for
                        # every candidate. Summing unnormalized paths would
                        # reward their combinatorial count even for flat input.
                        # KNOWN LIMITATION: each visible gesture state occupies
                        # at least one observed frame in this scoring model.
                        path_count = (math.lgamma(len(logp)) - math.lgamma(len(labels))
                                      - math.lgamma(len(logp) - len(labels) + 1))
                        total += log_mass - path_count
                scores.append(dict(candidate, visual_log_score=total))
        rows.append(dict(id=row['id'], candidates=sorted(scores, key=lambda x:x['visual_log_score'], reverse=True)))
    write_jsonl(output, rows)
    return dict(recordings=len(rows))


def evaluate(prediction_directory, references, output):
    predictions = read_jsonl(Path(prediction_directory) / 'predictions.jsonl')
    refs = {row['id']: row['text'] for row in read_jsonl(references)}
    ipa_pairs = []
    gesture_pairs = {name: [] for name in STREAMS}
    for row in predictions:
        target = text_tokens(refs[row['id']], 'ipa')
        ipa_pairs.append((target, row['tokens']))
        with np.load(Path(prediction_directory) / row['posterior']) as data:
            alphabet = ['<blank>'] + data['symbols'].tolist()
        lookup = {p: i for i,p in enumerate(alphabet)}
        targets = gesture_targets(torch.tensor([lookup[p] for p in target]), gesture_codes(alphabet))
        for j, (name, sequence) in enumerate(zip(STREAMS, targets)):
            gesture_pairs[name].append(([STATES[j][int(i)] for i in sequence], row['gestures'][name]))
    result = dict(IPA=corpus_metric(ipa_pairs),
                  gestures={name:corpus_metric(pairs) for name,pairs in gesture_pairs.items()})
    save_json(output, result)
    return result
