"""Learn personal updates from sequence loss on different known readings.

CTC marginalizes phone timing. No target text or phone-transition model is used
for prediction; exported arrays retain the complete model posterior.
"""
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .common import read_jsonl, save_json, seed_all, write_jsonl
from .ctc import collapse
from .data import load_motion, training_features
from .local_phone_learning import evaluate, motion_features, statistics
from .mandarin import symbols, text_tokens
from .mandarin_temporal import build_mandarin_model


def prepare(manifest, output):
    """Prepare known Mandarin readings without an acoustic alignment teacher."""
    alphabet = symbols('ipa')
    lookup = {phone: i for i, phone in enumerate(alphabet)}
    items = []
    for row in read_jsonl(manifest):
        raw, _ = load_motion(row['features'])
        items.append(dict(id=row['id'], speaker=row['speaker'], raw=torch.from_numpy(raw),
                          target=torch.tensor([lookup[p] for p in text_tokens(row['text'], 'ipa')]),
                          seconds=float(row['duration_seconds'])))
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(items=items, symbols=alphabet), destination)
    return dict(recordings=len(items), speakers=len({item['speaker'] for item in items}),
                reading_seconds=sum(item['seconds'] + 1. for item in items))


@dataclass(frozen=True)
class PersonalSequenceConfig:
    parameterization: str = 'full'
    code_dimension: int = 16
    output_frames: int = 1
    budget_seconds: float = 180.
    inner_steps: int = 32
    inner_batch_size: int = 4
    code_learning_rate: float = .001
    code_penalty: float = .0001
    query_size: int = 4
    learning_rate: float = .0001
    modulation_learning_rate: float = .01
    seed: int = 14283


class PersonalSequence(nn.Module):
    def __init__(self, base_config, code_dimension, output_frames):
        super().__init__()
        self.base = build_mandarin_model('temporal', base_config)
        self.code_dimension = code_dimension
        self.output_frames = output_frames
        width = base_config['width']
        self.input_dimension = base_config['input_dim'] // 2
        self.modulation = nn.Linear(code_dimension,
            2 * self.input_dimension + width * (1 + len(self.base.temporal)), bias=False)
        nn.init.normal_(self.modulation.weight, std=.1)

    def forward(self, x, lengths, code):
        d = self.input_dimension
        input_gain, input_offset, hidden_gain = self.modulation(code).split(
            [d, d, self.modulation.out_features - 2*d])
        gain = 2 * input_gain.sigmoid()
        x = torch.cat((x[..., :d] * gain + input_offset, x[..., d:] * gain), -1)
        mask = torch.arange(x.shape[1], device=x.device)[None] < lengths[:, None]
        hidden_gain = 2 * hidden_gain.reshape(1 + len(self.base.temporal), -1).sigmoid()
        x = (self.base.project(x) * hidden_gain[0]).masked_fill(~mask[..., None], 0.)
        for block, scale in zip(self.base.temporal, hidden_gain[1:]):
            x = (block(x, mask) * scale).masked_fill(~mask[..., None], 0.)
        return expand_time(self.base.head(x), self.output_frames)


class FullSequence(nn.Module):
    def __init__(self, base_config, output_frames):
        super().__init__()
        self.base = build_mandarin_model('temporal', base_config)
        self.output_frames = output_frames
        # Keep the class offset shared while adapting visual readout weights;
        # calibration cannot directly replace that offset with its frequencies.
        self.sites = [(name, tuple(value.shape)) for name, value in self.base.named_parameters()
                      if name != 'head.1.bias']
        self.modulation = nn.ParameterList([
            nn.Parameter(torch.zeros(shape[0])) for _, shape in self.sites])
        self.code_dimension = sum(int(np.prod(shape)) for _, shape in self.sites)

    def forward(self, x, lengths, code):
        selected, start = {}, 0
        for (name, shape), log_scale in zip(self.sites, self.modulation):
            size = int(np.prod(shape))
            change = code[start:start + size].view(shape)
            scale = (2 * log_scale.sigmoid()).view(-1, *([1] * (len(shape)-1)))
            selected[name] = self.base.get_parameter(name) + scale * change
            start += size
        return expand_time(torch.func.functional_call(self.base, selected, (x, lengths)),
                           self.output_frames)


def expand_time(logits, factor):
    # Distinct readout weights for each subframe learn its stage. The encoder
    # still receives each measured 25 Hz motion frame exactly once.
    return logits.reshape(logits.shape[0], logits.shape[1] * factor, logits.shape[-1] // factor)


def new_model(base_config, config):
    constructors = {
        'hidden': lambda: PersonalSequence(base_config, config.code_dimension, config.output_frames),
        'full': lambda: FullSequence(base_config, config.output_frames),
    }
    return constructors[config.parameterization]()


def batch(items, stats, augment=False):
    sequences = []
    for item in items:
        raw, target = item['raw'], item['target']
        minimum = len(target) + int((target[1:] == target[:-1]).sum())
        value = training_features(raw, stats, minimum) if augment else motion_features(raw, stats)
        sequences.append(value)
    return (pad_sequence(sequences, batch_first=True),
            torch.tensor([len(x) for x in sequences]),
            torch.cat([x['target'] for x in items]),
            torch.tensor([len(x['target']) for x in items]))


def loss(model, values, code):
    return sequence_loss(model(*values[:2], code), values)


def sequence_loss(logits, values):
    _, lengths, target, target_lengths = values
    logp = logits.log_softmax(-1).transpose(0, 1)
    return F.ctc_loss(logp, target, lengths * (logits.shape[1] // values[0].shape[1]), target_lengths,
                      reduction='sum') / target_lengths.sum()


def fit_code(model, items, stats, config, steps, rng):
    model.eval()
    code = torch.zeros(model.code_dimension, requires_grad=True)
    optimizer = torch.optim.Adam([code], lr=config.code_learning_rate)
    trace = []
    for _ in range(steps):
        selected = [items[int(i)] for i in rng.choice(len(items),
                    min(config.inner_batch_size, len(items)), replace=False)]
        value = loss(model, batch(selected, stats), code)
        objective = value + config.code_penalty * code.square().sum()
        # Only the code is updated during calibration. Omitting the inner
        # optimizer Jacobian gives the first-order meta-training approximation.
        gradient, = torch.autograd.grad(objective, code)
        optimizer.zero_grad(set_to_none=True)
        code.grad = gradient
        optimizer.step()
        trace.append(float(value.detach()))
    return code.detach(), trace


def episode(items, config, rng):
    order = rng.permutation(len(items))
    query = [items[int(i)] for i in order[:config.query_size]]
    support, seconds = [], 0.
    for index in order[config.query_size:]:
        item = items[int(index)]
        if seconds + item['seconds'] + 1. <= config.budget_seconds:
            support.append(item)
            seconds += item['seconds'] + 1.
    return support, query, seconds


def train(prepared, initialize, output, tasks=64, config=PersonalSequenceConfig()):
    started = time.perf_counter()
    seed_all(config.seed)
    rng = np.random.default_rng(config.seed)
    source = torch.load(prepared, map_location='cpu', weights_only=True)
    initial = torch.load(initialize, map_location='cpu', weights_only=True)
    initial['config'] = dict(initial['config'],
                             symbols=initial['config']['symbols'] * config.output_frames)
    initial['model']['head.1.weight'] = initial['model']['head.1.weight'].repeat(config.output_frames, 1)
    initial['model']['head.1.bias'] = initial['model']['head.1.bias'].repeat(config.output_frames)
    groups = {s: [x for x in source['items'] if x['speaker'] == s]
              for s in sorted({x['speaker'] for x in source['items']})}
    model = new_model(initial['config'], config)
    config = replace(config, code_dimension=model.code_dimension)
    model.base.load_state_dict(initial['model'])
    optimizer = torch.optim.AdamW([
        dict(params=model.base.parameters(), lr=config.learning_rate),
        dict(params=model.modulation.parameters(), lr=config.modulation_learning_rate)
    ], weight_decay=.0001)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    trace = []
    for step in range(tasks):
        person = sorted(groups)[step % len(groups)]
        support, query, seconds = episode(groups[person], config, rng)
        stats = statistics(support)
        query_batch = batch(query, stats)
        model.eval()
        with torch.no_grad():
            before = float(loss(model, query_batch, torch.zeros(config.code_dimension)))
        code, inner = fit_code(model, support, stats, config, config.inner_steps, rng)
        with torch.no_grad():
            after = float(loss(model, query_batch, code))
        model.train()
        optimizer.zero_grad(set_to_none=True)
        query_loss = loss(model, batch(query, stats, augment=True), code)
        query_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        record = dict(task=step + 1, speaker=person, support_seconds=seconds,
                      query_nll_before=before, query_nll_after=after,
                      code_norm=float(code.norm()), support_nll=inner[-1],
                      seconds=time.perf_counter()-started)
        trace.append(record)
        if step == 0 or (step + 1) % 20 == 0:
            print(json.dumps(record), flush=True)
    torch.save(dict(model=model.state_dict(), base_config=initial['config'],
                    personal_config=asdict(config), symbols=source['symbols'],
                    source_ids=[x['id'] for x in source['items']],
                    tasks=tasks), out/'checkpoint.pt')
    write_jsonl(out/'training.jsonl', trace)
    report = dict(source_recordings=len(source['items']), speakers=len(groups),
                  tasks=tasks, code_dimension=config.code_dimension,
                  training_seconds=time.perf_counter()-started)
    save_json(out/'training.json', report)
    return report


def load_model(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    config = PersonalSequenceConfig(**state['personal_config'])
    model = new_model(state['base_config'], config)
    model.load_state_dict(state['model'])
    return state, model.eval(), config


def adapt(prepared, checkpoint, output, steps=32):
    started = time.perf_counter()
    state, model, config = load_model(checkpoint)
    items = torch.load(prepared, map_location='cpu', weights_only=True)['items']
    seconds = sum(x['seconds'] + 1. for x in items)
    # DEFENSE: the public prepared input can exceed the promised calibration
    # duration; including those recordings would invalidate the few-minute task.
    if seconds > config.budget_seconds:
        raise ValueError('Calibration recordings and prompts exceed the time budget')
    stats = statistics(items)
    code, trace = fit_code(model, items, stats, config, steps,
                          np.random.default_rng(config.seed))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    state.update(code=code, stats=stats, reading_ids=[x['id'] for x in items],
                 reading_seconds=seconds)
    torch.save(state, out/'checkpoint.pt')
    report = dict(recordings=len(items), reading_seconds=seconds,
                  adapted_parameters=config.code_dimension, steps=steps,
                  calibration_nll=trace, adaptation_seconds=time.perf_counter()-started)
    save_json(out/'adaptation.json', report)
    return report


@torch.no_grad()
def predict(manifest, checkpoint, output):
    observations = ((row['id'], *load_motion(row['features'])) for row in read_jsonl(manifest))
    return predict_motion(observations, checkpoint, output)


@torch.no_grad()
def predict_motion(observations, checkpoint, output):
    """Predict from 25 Hz motion triples (sample_id, coordinates, times)."""
    started = time.perf_counter()
    state, model, config = load_model(checkpoint)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for sample_id, raw, timestamps in observations:
        x = motion_features(torch.as_tensor(raw), state['stats'])
        logp = model(x[None], torch.tensor([len(x)]), state['code'])[0].log_softmax(-1)
        token_ids = collapse(logp.argmax(-1).tolist())
        filename = sample_id + '.npz'
        event_times = timestamps[0] + np.arange(len(logp)) / (25. * config.output_frames)
        np.savez_compressed(out/filename, log_probs=logp.numpy(),
                            symbols=np.asarray(state['symbols']), timestamps=event_times)
        rows.append(dict(id=sample_id, tokens=[state['symbols'][i] for i in token_ids],
                         posterior=filename))
    write_jsonl(out/'predictions.jsonl', rows)
    return dict(recordings=len(rows), prediction_seconds=time.perf_counter()-started)
