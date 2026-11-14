"""Short-context IPA learning from explicit, head-normalized 3D mouth motion."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .common import read_jsonl, save_json, seed_all, write_jsonl
from .ctc import collapse
from .mandarin import pronunciation, pronunciation_tokens, text_tokens
from .metrics import corpus_metric
from .model import TemporalBlock
from .phone_units import phone_symbols


def extract(manifest, video_root, landmarks, output, per_speaker=None):
    import mediapipe as mp
    from .spectre import sample_video_frames

    rows = read_jsonl(manifest)
    if per_speaker is not None:
        rows = [row for person in sorted({r['speaker'] for r in rows})
                for row in sorted((r for r in rows if r['speaker'] == person),
                                  key=lambda r: r['duration_seconds'])[:per_speaker]]
    indices = sorted({i for c in mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS
                      for i in (c.start, c.end)} | {152})
    out = Path(output)
    (out / 'motion').mkdir(parents=True, exist_ok=True)
    completed = []
    started = time.perf_counter()
    for row in rows:
        target = out / 'motion' / (row['id'] + '.npz')
        if not target.exists():
            options = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(landmarks)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_faces=1, min_face_detection_confidence=.1,
                min_face_presence_confidence=.1, min_tracking_confidence=.1)
            seen, points = [], []
            with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
                for index, rgb, _ in sample_video_frames(Path(video_root) / (row['id'] + '.mp4')):
                    result = detector.detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), index * 40)
                    for face in result.face_landmarks:
                        # MediaPipe z uses image-width units; convert y to the
                        # same units before constructing the 3D head axes.
                        xyz = np.array([(p.x, p.y * rgb.shape[0] / rgb.shape[1], p.z)
                                        for p in face], dtype=np.float32)
                        origin = (xyz[33] + xyz[263]) / 2
                        eye_axis = xyz[263] - xyz[33]
                        scale = np.linalg.norm(eye_axis)
                        x_axis = eye_axis / scale
                        forehead = xyz[[10, 109, 338]].mean(0) - origin
                        y_axis = forehead - np.dot(forehead, x_axis) * x_axis
                        y_axis /= np.linalg.norm(y_axis)
                        basis = np.stack([x_axis, y_axis, np.cross(x_axis, y_axis)], axis=1)
                        points.append((xyz[indices] - origin) @ basis / scale)
                        seen.append(index)
            measured = np.stack(points)
            # Tracking gaps retain their original clock; interpolation is explicit
            # in the saved observation mask rather than changing phone durations.
            clock = np.arange(index + 1)
            motion = np.stack([np.interp(clock, seen, column)
                               for column in measured.reshape(len(measured), -1).T], axis=1)
            np.savez_compressed(target, points=motion.reshape(-1, len(indices), 3).astype(np.float32),
                timestamps=clock / 25., observed=np.isin(clock, seen), landmark_indices=indices,
                representation='MediaPipe weak-perspective 3D mouth and chin; eye-distance units; head axes removed')
        completed.append(dict(row, mouth_features=str(target.resolve())))
        write_jsonl(out / 'manifest.jsonl', completed)
        if len(completed) % 10 == 0 or len(completed) == len(rows):
            print(json.dumps(dict(extracted=len(completed), total=len(rows),
                                  seconds=round(time.perf_counter() - started, 2))), flush=True)
    return dict(recordings=len(completed), seconds=time.perf_counter() - started)


def _items(manifest, supervised=True, teacher=None):
    lookup = {token: index for index, token in enumerate(phone_symbols())}
    result = []
    for row in read_jsonl(manifest):
        with np.load(row['mouth_features'], allow_pickle=False) as data:
            raw = data['points'].reshape(len(data['points']), -1)
            times = data['timestamps']
        item = dict(row=row, raw=raw, times=times)
        if supervised:
            # Resolve polyphonic characters in the known full reading before
            # taking syllable windows; no reading enters prediction.
            reading = pronunciation(row['text'])
            item['target'] = np.array([lookup[t] for t in pronunciation_tokens(reading, 'ipa')])
            item['spans'] = []
            for span in row.get('syllable_spans', []):
                lo = max(0, np.searchsorted(times, span['start']) - 2)
                hi = min(len(times), np.searchsorted(times, span['end']) + 2)
                target = np.array([lookup[t] for t in pronunciation_tokens(
                    reading[span['char_start']:span['char_end']], 'ipa')])
                item['spans'].append((raw[lo:hi], target))
        result.append(item)
    if teacher:
        targets = {item['id']: item['occupancy'].numpy()
                   for item in torch.load(teacher, weights_only=True)['items']}
        result = [item for item in result if item['row']['id'] in targets]
        for item in result:
            item['occupancy'] = targets[item['row']['id']]
    return result


def _mean(items):
    return np.concatenate([item['raw'] for item in items]).mean(0)


def _features(raw, mean, scale):
    values = (raw - mean) / scale
    delta = np.diff(values, axis=0, prepend=values[:1])
    return torch.from_numpy(np.concatenate([values, delta], axis=1).astype(np.float32))


def _batch(pairs, scale):
    xs = [_features(raw, mean, scale) for raw, _, mean in pairs]
    targets = [torch.as_tensor(target, dtype=torch.long) for _, target, _ in pairs]
    return (pad_sequence(xs, batch_first=True), torch.tensor([len(x) for x in xs]),
            torch.cat(targets), torch.tensor([len(y) for y in targets]))


def _aligned_batch(items, mean, scale):
    xs = [_features(item['raw'], mean(item), scale) for item in items]
    targets = [torch.from_numpy(item['occupancy']) for item in items]
    return pad_sequence(xs, batch_first=True), torch.tensor([len(x) for x in xs]), pad_sequence(targets, batch_first=True)


class MouthPhoneModel(nn.Module):
    def __init__(self, input_dim, width=96):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(input_dim, width), nn.LayerNorm(width), nn.GELU())
        self.temporal = nn.ModuleList([TemporalBlock(width, d, .1) for d in (1, 2, 4)])
        self.head = nn.Linear(width, len(phone_symbols()))
        nn.init.constant_(self.head.bias, 0.)

    def forward(self, x, lengths):
        mask = torch.arange(x.shape[1])[None] < lengths[:, None]
        x = self.project(x).masked_fill(~mask[..., None], 0.)
        for block in self.temporal:
            x = block(x, mask)
        return self.head(x)


def _loss(model, batch):
    x, lengths, target, target_lengths = batch
    return nn.functional.ctc_loss(model(x, lengths).log_softmax(-1).transpose(0, 1),
        target, lengths, target_lengths, reduction='sum', zero_infinity=False) / target_lengths.sum()


def _aligned_loss(model, batch):
    x, lengths, target = batch
    return -(model(x, lengths).log_softmax(-1) * target).sum() / lengths.sum()


def _sample(items, count, rng):
    return [items[int(i)] for i in rng.choice(len(items), min(len(items), count), replace=False)]


def _update(model, optimizer, batch, objective=_loss):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = objective(model, batch)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 5.)
    optimizer.step()
    return float(loss.detach())


def train(manifest, output, steps=800, meta_steps=100, width=96, seed=6143, initialize=None, teacher=None):
    seed_all(seed)
    rng = np.random.default_rng(seed)
    items = _items(manifest, teacher=teacher)
    people = sorted({item['row']['speaker'] for item in items})
    own = {person: [item for item in items if item['row']['speaker'] == person] for person in people}
    means = {person: _mean(group) for person, group in own.items()}
    residual = np.concatenate([item['raw'] - means[item['row']['speaker']] for item in items])
    # A shared motion scale avoids amplifying tiny speaker-specific coordinate
    # jitter when the short reading set barely moves one part of the lip contour.
    scale = np.sqrt(residual.var(0) + .01 ** 2).astype(np.float32)
    model = MouthPhoneModel(items[0]['raw'].shape[1] * 2, width)
    if initialize:
        model.load_state_dict(torch.load(initialize, weights_only=True)['model'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    spans = [(raw, target, means[item['row']['speaker']])
             for item in items for raw, target in item['spans']]
    started = time.perf_counter()
    history = []
    objective = _aligned_loss if teacher else _loss
    for step in range(steps):
        if teacher:
            batch = _aligned_batch(_sample(items, 8, rng), lambda item: means[item['row']['speaker']], scale)
        elif step < steps // 3:
            pairs = _sample(spans, 32, rng)
            batch = _batch(pairs, scale)
        else:
            pairs = [(item['raw'], item['target'], means[item['row']['speaker']])
                     for item in _sample(items, 4, rng)]
            batch = _batch(pairs, scale)
        loss = _update(model, optimizer, batch, objective)
        if (step + 1) % 100 == 0:
            history.append(dict(stage='source', step=step + 1, loss=loss))
            print(json.dumps(history[-1]), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0002, weight_decay=.001)
    for episode in range(meta_steps):
        person = people[episode % len(people)]
        selected = _sample(own[person], 8, rng)
        support, query = selected[:-2], selected[-2:]
        mean = _mean(support)
        learner = copy.deepcopy(model)
        inner = torch.optim.SGD(learner.parameters(), lr=.002)
        support_batch = (_aligned_batch(support, lambda item: mean, scale) if teacher else
                         _batch([(item['raw'], item['target'], mean) for item in support], scale))
        for _ in range(2):
            _update(learner, inner, support_batch, objective)
        learner.eval()
        learner.zero_grad(set_to_none=True)
        query_batch = (_aligned_batch(query, lambda item: mean, scale) if teacher else
                       _batch([(item['raw'], item['target'], mean) for item in query], scale))
        loss = objective(learner, query_batch)
        loss.backward()
        optimizer.zero_grad(set_to_none=True)
        for base, adapted in zip(model.parameters(), learner.parameters()):
            base.grad = adapted.grad
        nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        if (episode + 1) % 25 == 0:
            history.append(dict(stage='post-adaptation-query', step=episode + 1, loss=float(loss.detach())))
            print(json.dumps(history[-1]), flush=True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    state = dict(model=model.state_dict(), input_dim=model.project[0].in_features, width=width,
                 mean=torch.from_numpy(_mean(items)), scale=torch.from_numpy(scale),
                 symbols=phone_symbols(), source_recordings=len(items), source_speakers=people,
                 supervision='audio-ctc-occupancy' if teacher else 'syllable-and-utterance-ctc')
    torch.save(state, output / 'checkpoint.pt')
    report = dict(recordings=len(items), source_steps=steps, meta_steps=meta_steps,
                  seconds=time.perf_counter() - started, trace=history)
    save_json(output / 'run.json', report)
    return report


def adapt(manifest, checkpoint, output, steps=2, learning_rate=.002, teacher=None):
    items = _items(manifest, teacher=teacher)
    state = torch.load(checkpoint, weights_only=True)
    model = MouthPhoneModel(state['input_dim'], state['width'])
    model.load_state_dict(state['model'])
    mean, scale = _mean(items), state['scale'].numpy()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    started = time.perf_counter()
    batch = (_aligned_batch(items, lambda item: mean, scale) if teacher else
             _batch([(item['raw'], item['target'], mean) for item in items], scale))
    for _ in range(steps):
        _update(model, optimizer, batch, _aligned_loss if teacher else _loss)
    state.update(model=model.state_dict(), mean=torch.from_numpy(mean),
                 calibration_ids=[item['row']['id'] for item in items])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(state, output / 'checkpoint.pt')
    report = dict(recordings=len(items), charged_seconds=sum(item['row']['duration_seconds'] + 1 for item in items),
                  steps=steps, seconds=time.perf_counter() - started)
    save_json(output / 'run.json', report)
    return report


def calibrate_events(manifest, checkpoint, output):
    items = _items(manifest)
    state = torch.load(checkpoint, weights_only=True)
    model = MouthPhoneModel(state['input_dim'], state['width'])
    model.load_state_dict(state['model'])
    model.eval()
    x, lengths, target, target_lengths = _batch(
        [(item['raw'], item['target'], state['mean'].numpy()) for item in items], state['scale'].numpy())
    with torch.no_grad():
        logits = model(x, lengths)
    blank = nn.Parameter(torch.zeros(()))
    direction = torch.zeros(len(state['symbols']))
    direction[0] = 1.
    optimizer = torch.optim.LBFGS([blank], lr=1., max_iter=32, line_search_fn='strong_wolfe')

    def objective():
        optimizer.zero_grad()
        logp = (logits + blank * direction).log_softmax(-1).transpose(0, 1)
        loss = nn.functional.ctc_loss(logp, target, lengths, target_lengths,
                                     reduction='sum') / target_lengths.sum()
        loss.backward()
        return loss

    started = time.perf_counter()
    before = float(objective().detach())
    optimizer.step(objective)
    after = float(objective().detach())
    # Acoustic CTC blank is alignment slack, not visible silence. Fit only this
    # event-rate offset from the known reading; relative IPA odds stay fixed.
    state['model']['head.bias'][0] += blank.detach()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(state, output / 'checkpoint.pt')
    report = dict(blank_logit_offset=float(blank.detach()), support_nll_before=before,
                  support_nll_after=after, seconds=time.perf_counter() - started)
    save_json(output / 'run.json', report)
    return report


@torch.inference_mode()
def predict(manifest, checkpoint, output):
    state = torch.load(checkpoint, weights_only=True)
    model = MouthPhoneModel(state['input_dim'], state['width'])
    model.load_state_dict(state['model'])
    model.eval()
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    predictions = []
    for item in _items(manifest, supervised=False):
        x = _features(item['raw'], state['mean'].numpy(), state['scale'].numpy())
        logp = model(x[None], torch.tensor([len(x)])).log_softmax(-1)[0].numpy()
        phones = [state['symbols'][i] for i in collapse(logp.argmax(-1))]
        filename = item['row']['id'] + '.npz'
        np.savez_compressed(out / filename, log_probs=logp,
                            symbols=state['symbols'], timestamps=item['times'])
        predictions.append(dict(id=item['row']['id'], unit='ipa', tokens=phones,
                                greedy_tokens=phones, ipa=' '.join(phones), posterior=filename))
    write_jsonl(out / 'predictions.jsonl', predictions)
    return dict(recordings=len(predictions))


def evaluate(manifest, predictions, output):
    from .ctc import sequence_logprob
    references = read_jsonl(manifest)
    predicted = {row['id']: row for row in read_jsonl(predictions)}
    pairs, nll = [], 0.
    for reference in references:
        actual = predicted[reference['id']]
        target = text_tokens(reference['text'], 'ipa')
        pairs.append((target, actual['tokens']))
        with np.load(Path(predictions).parent / actual['posterior'], allow_pickle=False) as data:
            alphabet = data['symbols'].tolist()
            nll -= sequence_logprob(data['log_probs'], [alphabet.index(p) for p in target])
    score = corpus_metric(pairs)
    report = dict(recordings=len(references), phone_error=score,
                  nll_per_reference_phone=nll / score['reference_units'])
    save_json(output, report)
    return report
