"""Personal sequence learning with complementary measurements of 3D mouth motion."""
from dataclasses import asdict, replace
from pathlib import Path
import json
import time

import numpy as np
import torch

from .articulatory_dynamics import mouth_state
from .common import read_jsonl, save_json, seed_all, write_jsonl
from .data import load_motion
from .mandarin import symbols, text_tokens
from . import personal_sequence as sequence


def mouth_landmarks(path):
    with np.load(path, allow_pickle=False) as data:
        return torch.from_numpy(data['points'].reshape(len(data['points']), -1)), data['timestamps']


def mouth_motion(features, mouth_features, representation='measurements'):
    raw, timestamps = load_motion(features)
    extractor = {'measurements': mouth_state, 'landmarks': mouth_landmarks}[representation]
    measurements, measured_times = extractor(mouth_features)
    # Both extractors observe the same video. Sample their measurements on the
    # original motion clock; concatenating frame indices would hide clock drift.
    sampled = np.stack([np.interp(timestamps, measured_times, coordinate)
                        for coordinate in measurements.numpy().T], axis=1)
    return np.concatenate([raw, sampled], axis=1).astype(np.float32), timestamps


def prepare(manifest, mouth_root, output, available_only=False, representation='measurements'):
    rows = read_jsonl(manifest)
    root = Path(mouth_root)
    if available_only:
        rows = [row for row in rows if (root / (row['id'] + '.npz')).exists()]
    alphabet = symbols('ipa')
    lookup = {phone: index for index, phone in enumerate(alphabet)}
    items = []
    for row in rows:
        raw, _ = mouth_motion(row['features'], root / (row['id'] + '.npz'), representation)
        items.append(dict(id=row['id'], speaker=row['speaker'], raw=torch.from_numpy(raw),
                          target=torch.tensor([lookup[p] for p in text_tokens(row['text'], 'ipa')]),
                          seconds=float(row['duration_seconds'])))
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(items=items, symbols=alphabet, mouth_representation=representation), path)
    return dict(recordings=len(items), speakers=len({x['speaker'] for x in items}),
                reading_seconds=sum(x['seconds'] + 1. for x in items))


def extend_projection(checkpoint, input_dimension):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    original = state['model']['project.0.weight']
    old_dimension = original.shape[1] // 2
    expanded = original.new_zeros(original.shape[0], input_dimension * 2)
    # Features are [positions, differences]. Moving the old difference columns
    # preserves the pretrained function while the new measurements start at zero.
    expanded[:, :old_dimension] = original[:, :old_dimension]
    expanded[:, input_dimension:input_dimension + old_dimension] = original[:, old_dimension:]
    state['model']['project.0.weight'] = expanded
    state['config']['input_dim'] = input_dimension * 2
    return state, old_dimension


def train(prepared, initialize, output, tasks=64,
          config=sequence.PersonalSequenceConfig(learning_rate=.001, modulation_learning_rate=0.)):
    started = time.perf_counter()
    seed_all(config.seed)
    rng = np.random.default_rng(config.seed)
    data = torch.load(prepared, map_location='cpu', weights_only=True)
    initial, old_dimension = extend_projection(initialize, data['items'][0]['raw'].shape[-1])
    initial['config']['symbols'] *= config.output_frames
    initial['model']['head.1.weight'] = initial['model']['head.1.weight'].repeat(config.output_frames, 1)
    initial['model']['head.1.bias'] = initial['model']['head.1.bias'].repeat(config.output_frames)
    model = sequence.new_model(initial['config'], config)
    config = replace(config, code_dimension=model.code_dimension)
    model.base.load_state_dict(initial['model'])
    model.requires_grad_(False)
    projection = model.base.project[0].weight
    projection.requires_grad_(True)
    dimension = initial['config']['input_dim'] // 2
    trainable = torch.zeros_like(projection)
    trainable[:, old_dimension:dimension] = 1
    trainable[:, dimension + old_dimension:] = 1
    # The paired mouth subset is much smaller than the base's training set.
    # Only its new input connections learn from these source tasks; the inner
    # personal update can still adapt every visual weight from known readings.
    projection.register_hook(lambda gradient: gradient * trainable)
    optimizer = torch.optim.Adam([projection], lr=config.learning_rate)
    groups = {person: [x for x in data['items'] if x['speaker'] == person]
              for person in sorted({x['speaker'] for x in data['items']})}
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    trace = []
    for step in range(tasks):
        person = sorted(groups)[step % len(groups)]
        support, query, seconds = sequence.episode(groups[person], config, rng)
        stats = sequence.statistics(support)
        code, inner = sequence.fit_code(model, support, stats, config, config.inner_steps, rng)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        query_loss = sequence.loss(model, sequence.batch(query, stats, augment=True), code)
        query_loss.backward()
        torch.nn.utils.clip_grad_norm_([projection], 5.)
        optimizer.step()
        record = dict(task=step + 1, speaker=person, support_seconds=seconds,
                      query_nll=float(query_loss.detach()), support_nll=inner[-1],
                      seconds=time.perf_counter() - started)
        trace.append(record)
        if step == 0 or (step + 1) % 20 == 0:
            print(json.dumps(record), flush=True)
    torch.save(dict(model=model.state_dict(), base_config=initial['config'],
                    personal_config=asdict(config), symbols=data['symbols'],
                    source_ids=[x['id'] for x in data['items']], tasks=tasks,
                    shared_trainable='new mouth input connections',
                    mouth_representation=data['mouth_representation']), out / 'checkpoint.pt')
    write_jsonl(out / 'training.jsonl', trace)
    report = dict(source_recordings=len(data['items']), speakers=len(groups), tasks=tasks,
                  source_trainable_parameters=int(trainable.sum()),
                  training_seconds=time.perf_counter() - started)
    save_json(out / 'training.json', report)
    return report


adapt = sequence.adapt
evaluate = sequence.evaluate


def predict(manifest, mouth_root, checkpoint, output):
    root = Path(mouth_root)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    observations = ((row['id'], *mouth_motion(row['features'], root / (row['id'] + '.npz'),
                                             state['mouth_representation']))
                    for row in read_jsonl(manifest))
    return sequence.predict_motion(observations, checkpoint, output)
