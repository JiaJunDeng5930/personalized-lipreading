"""Train, personalize and run the duration-aware video-to-IPA recognizer."""
from __future__ import annotations

from dataclasses import asdict, replace
import json
from math import expm1
from pathlib import Path
import random
import time
import unicodedata

import numpy as np
import torch

from .common import choose_device, read_jsonl, save_json, seed_all, write_jsonl
from .duration_graph import DurationGraph, logsumexp, rendered_acceptor, sequence_acceptor
from .duration_recognizer import DurationRecognizer, Observations, RecognizerConfig


CHECKPOINT_SCHEMA = 'lip3d.duration-recognizer.v1'
TEXT_PROMPT = (
    'Transcribe the actual speech from uncertain International Phonetic Alphabet sequences. '
    'Use ordinary written language, preserving language switches. The sequences are '
    'video-based pronunciation hypotheses and may contain substitutions, deletions and '
    'insertions. Most probability mass can lie outside the displayed hypotheses. '
    'Use the evidence to infer spoken words and keep the observed subject matter. '
    'Return JSON with the input id and one text string. Use an empty text string if '
    'you cannot recover speech.'
)


def read_inventory(path):
    symbols = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(symbols, list) or not symbols or any(not isinstance(s, str) for s in symbols):
        raise ValueError('The IPA inventory must be a nonempty JSON array of IPA units')
    symbols = tuple(unicodedata.normalize('NFC', symbol) for symbol in symbols)
    if len(symbols) != len(set(symbols)) or any(not s or s.startswith(('<', '˥', '˦', '˧', '˨', '˩', 'ʰ'))
                                               for s in symbols):
        raise ValueError('Use unique IPA units with modifiers attached to their carrier')
    return symbols


def targets(row, symbols):
    unit_ids = {symbol: i for i, symbol in enumerate(symbols)}
    variants = row.get('ipa_variants')
    if variants is None and 'ipa' in row:
        variants = [row['ipa']]
    if not isinstance(variants, list) or not variants or any(not isinstance(ref, list) for ref in variants):
        raise ValueError(f'{row["id"]}: expected ipa or ipa_variants with complete unit sequences')
    references = []
    for ref in variants:
        positions = []
        for position in ref:
            choices = position if isinstance(position, list) else [position]
            try:
                positions.append(tuple(unit_ids[unicodedata.normalize('NFC', unit)] for unit in choices))
            except (KeyError, TypeError) as error:
                raise ValueError(f'{row["id"]}: unsupported IPA unit in {position!r}') from error
        references.append(positions)
    return sequence_acceptor(references, len(symbols))


def load_model(path, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['schema'] != CHECKPOINT_SCHEMA:
        raise ValueError('Unsupported duration recognizer checkpoint')
    model = DurationRecognizer(RecognizerConfig(**state['config']), state['symbols'])
    model.load_state_dict(state['parameters'])
    return model.to(choose_device(device)), state.get('speaker')


def save_model(path, model, speaker):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.pt')
    torch.save(dict(schema=CHECKPOINT_SCHEMA, config=asdict(model.config),
                    symbols=model.symbols, parameters=model.state_dict(), speaker=speaker), temporary)
    temporary.replace(path)


def load_teacher(path, symbols):
    teacher = torch.load(path, map_location='cpu', weights_only=True)
    columns = [teacher['symbols'].index('<blank>')]
    columns.extend(teacher['symbols'].index(symbol) for symbol in symbols)
    return {item['id']: item['occupancy'][:, columns].float() for item in teacher['items']}


def teacher_loss(graph, occupancy, events=False):
    # These local training hints leave all graph paths available.
    if occupancy.shape != (graph.intervals, len(graph.symbols) + 1):
        raise ValueError('Audio timing hints and observation clock differ')
    scores = graph.scores
    local = (scores.start[:-1] + scores.end[:-1] + scores.duration[0] if events
             else scores.hold.mean(dim=1))
    logits = torch.cat((scores.skip[:, None], local), dim=1)
    return -(occupancy * logits.log_softmax(dim=1)).sum(dim=1).mean()


def train(manifest, output, device='cpu', epochs=3, steps=None, rate=.001,
          seed=0, inventory=None, initialize=None, personal=False,
          budget_seconds=None, timing_hints=None, event_hints=None, warmup_steps=0, validation=None,
          hold_context=None):
    started = time.monotonic()
    seed_all(seed)
    rows = read_jsonl(manifest)
    if not rows or epochs < 1 or steps is not None and steps < 1 or rate <= 0 or warmup_steps < 0:
        raise ValueError('Expected training recordings and positive optimization settings')
    if initialize is not None:
        model, prior_speaker = load_model(initialize, device)
        if hold_context is not None and hold_context != model.config.hold_context:
            if model.config.hold_context or hold_context <= 0 or personal:
                raise ValueError('Additional hold context can only be enabled during shared training')
            expanded = DurationRecognizer(replace(model.config, hold_context=hold_context), model.symbols)
            expanded.load_state_dict(model.state_dict(), strict=False)
            model = expanded.to(choose_device(device))
    else:
        if personal or inventory is None:
            raise ValueError('Initialize from a shared checkpoint or supply a source IPA inventory')
        with np.load(rows[0]['observations'], allow_pickle=False) as first:
            config = RecognizerConfig(first['appearance'].shape[1], first['geometry'].shape[1],
                                      hold_context=hold_context or 0.)
        model = DurationRecognizer(config, read_inventory(inventory)).to(choose_device(device))
        prior_speaker = None
    speakers = {row.get('speaker') for row in rows}
    if personal and (len(speakers) != 1 or prior_speaker not in (None, next(iter(speakers)))):
        raise ValueError('Personal calibration requires one matching speaker')
    if not personal and prior_speaker is not None:
        raise ValueError('A personal model cannot initialize shared training')
    speaker = next(iter(speakers)) if personal else None
    references = [targets(row, model.symbols) for row in rows]
    teacher = load_teacher(timing_hints, model.symbols) if timing_hints else {}
    events = load_teacher(event_hints, model.symbols) if event_hints else {}
    timed = [i for i, row in enumerate(rows) if row['id'] in teacher or row['id'] in events]
    if warmup_steps and not timed:
        raise ValueError('Warmup requires matching timing hints')
    optimizer = torch.optim.AdamW(model.train_parameters(personal), lr=rate)
    rng = random.Random(seed)
    items = []
    if warmup_steps:
        warmup = list(timed)
        rng.shuffle(warmup)
        items.extend((warmup[i % len(warmup)], True) for i in range(warmup_steps))
    for _ in range(epochs):
        order = list(range(len(rows)))
        rng.shuffle(order)
        items.extend((index, False) for index in order)
    updates, losses = 0, []
    model.train()
    for index, warmup in items:
        if steps is not None and updates >= steps:
            break
        if budget_seconds is not None and time.monotonic() - started >= budget_seconds:
            break
        row = rows[index]
        graph = model(Observations.load(row['observations'], model.config))
        optimizer.zero_grad(set_to_none=True)
        try:
            auxiliary = []
            if row['id'] in teacher:
                auxiliary.append(teacher_loss(graph, teacher[row['id']]))
            if row['id'] in events:
                auxiliary.append(teacher_loss(graph, events[row['id']], events=True))
            if warmup:
                loss = sum(auxiliary) / len(auxiliary)
            else:
                loss = graph.loss(references[index]) / max(1, graph.intervals)
                if auxiliary:
                    loss = loss + .15 * sum(auxiliary) / len(auxiliary)
        except ValueError as error:
            raise ValueError(f'{row["id"]}: {error}') from error
        if not loss.isfinite().item():
            raise ValueError(f'{row["id"]}: nonfinite training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        updates += 1
        losses.append(float(loss.detach()))
        if updates % 25 == 0:
            print(json.dumps(dict(updates=updates, loss=float(np.mean(losses[-25:])),
                                  seconds=time.monotonic() - started)), flush=True)
    if not updates:
        raise ValueError('No optimization step completed within the budget')
    save_model(output, model, speaker)
    elapsed = time.monotonic() - started
    result = dict(recordings=len(rows), updates=updates, seconds=elapsed, speaker=speaker,
                  loss_first=float(np.mean(losses[:25])), loss_last=float(np.mean(losses[-25:])))
    if validation is not None:
        with torch.no_grad():
            losses = []
            for row in read_jsonl(validation):
                graph = model(Observations.load(row['observations'], model.config))
                losses.append(graph.loss(targets(row, model.symbols)).item())
            if not losses:
                raise ValueError('Validation manifest has no recordings')
            result.update(validation_recordings=len(losses), validation_nll=float(np.mean(losses)))
    save_json(Path(output).with_suffix('.json'), result)
    return result


@torch.inference_mode()
def predict(manifest, checkpoint, output, device='cpu', beam=32, top=8, block_size=128):
    from hashlib import sha256

    model, speaker = load_model(checkpoint, device)
    model.eval()
    rows = read_jsonl(manifest)
    if not rows:
        raise ValueError('Query manifest has no recordings')
    output = Path(output)
    predictions = []
    for row in rows:
        result = dict(id=row['id'])
        if row.get('status') == 'failed':
            predictions.append(dict(result, status='failed', error=row.get('error', 'Capture failed')))
            continue
        try:
            if speaker is not None and row.get('speaker') != speaker:
                raise ValueError('Query speaker does not match the personal checkpoint')
            graph = model(Observations.load(row['observations'], model.config), block_size=block_size)
            candidates, normalizer = graph.candidates(width=beam, count=top)
            path = output / 'graphs' / (sha256(row['id'].encode()).hexdigest() + '.npz')
            graph.save(path, normalizer=normalizer)
            log_scores = torch.tensor([score for _, score in candidates], dtype=torch.float64)
            omitted = max(0., -expm1(logsumexp(log_scores, dim=0).item()))
            result.update(status='ok', graph=str(path.resolve()), omitted_probability=omitted,
                          candidates=[dict(ipa=list(sequence), log_probability=score)
                                      for sequence, score in candidates])
        except (OSError, KeyError, ValueError) as error:
            result.update(status='failed', error=str(error))
        predictions.append(result)
    write_jsonl(output / 'predictions.jsonl', predictions)
    return dict(recordings=len(rows), failed=sum(row['status'] != 'ok' for row in predictions))


def text_requests(predictions, output, id_map):
    """Produce anonymous IPA-only requests for a separate language model."""
    rows = read_jsonl(predictions)
    if not rows:
        raise ValueError('Prediction manifest has no recordings')
    mapping, requests = {}, []
    for i, row in enumerate(rows, start=1):
        key = f'ipa-{i:04d}'
        mapping[key] = row['id']
        if row['status'] == 'ok':
            evidence = dict(id=key, candidates=row['candidates'],
                            omitted_probability=row['omitted_probability'])
            messages = [dict(role='system', content=TEXT_PROMPT),
                        dict(role='user', content=json.dumps(evidence, ensure_ascii=False))]
            requests.append(dict(id=key, messages=messages))
    save_json(id_map, mapping)
    write_jsonl(output, requests)
    return dict(recordings=len(rows), requests=len(requests))


@torch.inference_mode()
def score(path, ipa=None, units=None):
    graph = DurationGraph.load(path)
    if (ipa is None) == (units is None):
        raise ValueError('Supply either a rendered IPA string or canonical IPA units')
    acceptor = (rendered_acceptor(ipa, graph.symbols) if ipa is not None
                else targets(dict(id='query', ipa=units), graph.symbols))
    value = graph.path_weights(acceptor).item() - graph.path_weights().item()
    return dict(log_probability=value if np.isfinite(value) else None, reachable=np.isfinite(value).item())
