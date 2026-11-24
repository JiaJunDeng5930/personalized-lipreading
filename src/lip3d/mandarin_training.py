"""Motion-only Mandarin CTC with bounded personal reading adaptation."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import uuid

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .common import read_jsonl, save_json, seed_all, sha256, write_jsonl
from .ctc import collapse, logadd
from .data import features, load_motion, motion_observation_support, training_features
from .mandarin import (label_version, PronunciationDecoder, normalize_text, pronunciation,
                       pronunciation_tokens, symbols, tokens_to_pinyin)
from .mandarin_temporal import HistoryTemporalCTC, build_mandarin_model


GEOMETRY_KEYS = ('extractor', 'checkpoint_sha256', 'landmark_sha256', 'preprocessing')
CTC_CHECKPOINT_SCHEMA = 'lip3d.mandarin-ctc.v1'
HISTORY_CHECKPOINT_SCHEMA = 'lip3d.mandarin-history-ctc.v1'


def checkpoint_architecture(state):
    architecture = state.get('architecture', 'gru')
    expected = HISTORY_CHECKPOINT_SCHEMA if architecture == 'history-ctc' else CTC_CHECKPOINT_SCHEMA
    if state['schema'] != expected:
        raise ValueError('Mandarin checkpoint schema and architecture mismatch')
    return architecture


def geometry_identity(path):
    with np.load(path, allow_pickle=False) as cache:
        metadata = json.loads(str(cache['metadata']))
    if metadata.get('extractor') == 'SPECTRE official weights, renderer-free':
        # SPECTRE's existing cache names the crop identity differently. Normalize
        # that field only; its distinct extractor and model hashes remain bound.
        metadata = dict(metadata, preprocessing=metadata['preprocessing_version'])
    # DEFENSE: identical tensor dimensions do not make different face extractors
    # interchangeable; source and personal training bind their geometry identity.
    if not all(key in metadata for key in GEOMETRY_KEYS):
        raise ValueError('Mandarin motion requires an identified geometry extractor')
    return {key: metadata[key] for key in GEOMETRY_KEYS}


def load_observation(row):
    geometry = geometry_identity(row['features'])
    if 'mesh_features' in row:
        from .mesh_speech import load_mesh_features
        raw, times, metadata = load_mesh_features(row['mesh_features'])
        # DEFENSE: a cached mesh prior may have been extracted from another
        # recording or an earlier reconstruction of the same recording.
        if metadata['source_motion_sha256'] != sha256(row['features']):
            raise ValueError(f'Mesh prior/source motion mismatch: {row["id"]}')
        identity = dict(representation='mesh_speech', dimension=512, frame_rate=50.0,
            geometry=geometry, backbone_sha256=metadata['backbone_sha256'],
            flame_sha256=metadata['geometry_sha256'])
    else:
        raw, times = load_motion(row['features'])
        identity = dict(representation='flame_expression_jaw', dimension=53,
                        frame_rate=25.0, geometry=geometry)
    return raw, times, identity


def observation_support(row, times):
    # A mesh cache has its own support and temporal footprint. The SMIRK
    # detector status alone does not establish that the mesh feature is absent.
    return None if 'mesh_features' in row else motion_observation_support(row['features'], times)


def _load_items(rows, unit, alphabet, geometry, span_weight=0.0, with_support=False):
    lookup = {token: index for index, token in enumerate(alphabet)}
    items = []
    for row in rows:
        raw, times, identity = load_observation(row)
        # DEFENSE: manifests may mix caches from independently reconstructed faces.
        if identity != geometry:
            raise ValueError(f'Geometry identity mismatch: {row["id"]}')
        reading = pronunciation(row['text'])
        target = np.asarray([lookup[t] for t in pronunciation_tokens(reading, unit)], dtype=np.int64)
        required = len(target) + int(np.sum(target[1:] == target[:-1]))
        # DEFENSE: an external transcript may be longer than any possible CTC path.
        if required > len(raw):
            raise ValueError(f'CTC impossible for recording {row["id"]}')
        observed = observation_support(row, times) if with_support else None
        spans, span_observations = [], []
        if span_weight:
            # DEFENSE: an explicitly selected time-supervised experiment must
            # actually have source/calibration alignment observations.
            if not row.get('syllable_spans'):
                raise ValueError(f'Missing syllable_spans: {row["id"]}')
            for span in row['syllable_spans']:
                start, end = float(span['start']), float(span['end'])
                # DEFENSE: imported audio alignment must lie on this video's clock.
                if not 0 <= start < end <= times[-1] + .08:
                    raise ValueError(f'Invalid aligned syllable interval: {row["id"]}')
                context = round(.08 * geometry['frame_rate'])
                lo = max(0, int(np.searchsorted(times, start)) - context)
                hi = min(len(raw), int(np.searchsorted(times, end)) + context)
                a, b = int(span['char_start']), int(span['char_end'])
                # DEFENSE: independent single-character conversion misreads
                # polyphones such as 乐 in 音乐. Bind spans to the whole-script reading.
                if not (0 <= a < b <= len(reading) and
                        normalize_text(row['text'])[a:b] == normalize_text(span['text'])):
                    raise ValueError(f'Aligned syllable character offsets mismatch: {row["id"]}')
                y = np.asarray([lookup[t] for t in pronunciation_tokens(reading[a:b], unit)], np.int64)
                minimum = len(y) + int(np.sum(y[1:] == y[:-1]))
                # DEFENSE: zero-duration CTC alignment artifacts cannot supervise
                # a short recording; do not reinterpret them as a whole sentence.
                if hi - lo < minimum:
                    raise ValueError(f'Aligned syllable too short: {row["id"]}')
                spans.append((raw[lo:hi], y))
                span_observations.append(None if observed is None else observed[lo:hi])
        recorded = max(float(row.get('duration_seconds', 0.0)),
                       float(times[-1] - times[0] + 1 / geometry['frame_rate']))
        items.append(dict(row=row, raw=raw, target=target, spans=spans, seconds=recorded,
                          observed=observed, span_observations=span_observations))
    return items


def _statistics(items):
    frames = np.concatenate([item['raw'] if item.get('observed') is None else item['raw'][item['observed']]
                             for item in items]).astype(np.float64)
    if not len(frames):
        raise ValueError('No observed camera frames to fit motion statistics')
    return dict(mean=frames.mean(0).astype(np.float32),
                std=np.maximum(frames.std(0), 1e-4).astype(np.float32), frames=len(frames))


def _batch(pairs, augment, observations=None):
    xs, ys, masks = [], [], []
    paired_support = observations if observations is not None else [None] * len(pairs)
    for (raw, target, stats), observed in zip(pairs, paired_support, strict=True):
        minimum = len(target) + int(np.sum(target[1:] == target[:-1]))
        if augment:
            value = training_features(raw, stats, minimum, observation_support=observed)
            if observed is not None:
                value, observed = value
        else:
            value = features(raw, stats)
        xs.append(torch.from_numpy(value))
        ys.append(torch.from_numpy(target))
        if observations is not None:
            masks.append(torch.ones(len(value), dtype=torch.bool) if observed is None else torch.from_numpy(observed))
    batch = (pad_sequence(xs, batch_first=True), torch.tensor([len(x) for x in xs]),
             torch.cat(ys), torch.tensor([len(y) for y in ys]))
    return (*batch, pad_sequence(masks, batch_first=True)) if masks else batch


def _loss(model, batch):
    x, lengths, target, target_lengths, *support = batch
    if isinstance(model, HistoryTemporalCTC):
        sequences = target.tolist()
        start = 0
        scores = []
        for distribution, phones in zip(model(x, lengths, *support), target_lengths.tolist(), strict=True):
            scores.append(distribution.sequence_logprobs([sequences[start:start + phones]])[0])
            start += phones
        return -torch.stack(scores).sum() / target_lengths.sum()
    logits = model(x, lengths)
    return torch.nn.functional.ctc_loss(logits.log_softmax(-1).transpose(0, 1),
        target, lengths, target_lengths, blank=0, reduction='sum',
        zero_infinity=False) / target_lengths.sum()


def _rebase_normalization(model, old, new):
    # Preserve the initialized function exactly while expressing it in the
    # personal mean/scale coordinates. Deltas have scale but no offset.
    ratio = new['std'] / old['std']
    scale = torch.from_numpy(np.concatenate([ratio, ratio]))
    shift = torch.from_numpy(np.concatenate([(new['mean'] - old['mean']) / old['std'],
                                             np.zeros_like(new['mean'])]))
    with torch.no_grad():
        linear = model.project[0]
        linear.bias.add_(linear.weight @ shift)
        linear.weight.mul_(scale[None])


def train(manifest, output, unit='ipa', steps=1200, batch_size=8,
          lr=.001, seed=6143, base=None, budget_seconds=300.0,
          prompt_overhead_seconds=1.0, span_weight=0.0, span_warmup_steps=0, width=64, hidden=64,
          layers=2, normalization='speaker', augment=True, initialize=None,
          architecture=None, source_normalization=None, freeze_visual=False):
    # DEFENSE: public numeric controls define finite optimization and reading bounds.
    if (steps < 0 or batch_size < 1 or not np.isfinite(lr) or lr <= 0 or
        not np.isfinite(budget_seconds) or budget_seconds <= 0 or
        not np.isfinite(prompt_overhead_seconds) or prompt_overhead_seconds < 0 or
        not np.isfinite(span_weight) or span_weight < 0 or not 0 <= span_warmup_steps <= steps or
        width < 1 or hidden < 1 or layers < 1):
        raise ValueError('Invalid optimization or calibration budget')
    started = time.perf_counter()
    seed_all(seed)
    rows = read_jsonl(manifest)
    selected = [r for r in rows if r['split'] == ('calibration' if base else 'train')]
    # DEFENSE: a misspelled split must never train and report a successful empty run.
    if not selected:
        raise ValueError('No selected training/calibration recordings')
    # DEFENSE: a personal reading manifest must not pool multiple people's data.
    if base and len({r['speaker'] for r in selected}) != 1:
        raise ValueError('Personal calibration requires exactly one speaker')
    # DEFENSE: simultaneous initializers would silently replace one another.
    if base and initialize:
        raise ValueError('Choose personal adaptation or source continuation, not both')
    alphabet = symbols(unit)
    _, _, geometry = load_observation(selected[0])
    config = dict(input_dim=2 * geometry['dimension'], width=width, layers=layers,
                  dropout=.1, symbols=len(alphabet))
    previous = None
    add_history = False
    if base or initialize:
        previous = torch.load(base or initialize, map_location='cpu', weights_only=True)
        previous_architecture = checkpoint_architecture(previous)
        personal_readings = previous.get('normalization_reading_ids')
        if previous.get('base_sha256') is not None:
            personal_readings = previous['training_ids']
        # DEFENSE: a coordinate initializer or personal checkpoint has already
        # consumed readings. Replacing them during continuation would charge only
        # the new set and let multiple training stages bypass the reading budget.
        if personal_readings is not None and set(personal_readings) != {r['id'] for r in selected}:
            raise ValueError('Personal continuation requires the same calibration reading set')
        # DEFENSE: changing the unit inventory or face reconstruction changes the
        # meaning of the learned classifier even when parameter shapes agree.
        if (previous['unit'] != unit or
            previous['symbols'] != alphabet or previous['label_version'] != label_version(unit) or
            previous['geometry_identity'] != geometry):
            raise ValueError('Mandarin base unit/alphabet/geometry mismatch')
        previous_normalization = previous.get('source_normalization', 'pooled')
        add_history = architecture == 'history-ctc' and previous_architecture == 'temporal'
        # DEFENSE: CLI continuation may request a different architecture or input
        # coordinate meaning from the supplied learned checkpoint.
        if ((architecture is not None and architecture != previous_architecture and not add_history) or
                (source_normalization is not None and source_normalization != previous_normalization)):
            raise ValueError('Continuation requires the checkpoint architecture and source normalization')
        architecture = architecture if add_history else previous_architecture
        source_normalization = previous_normalization
        config = previous['config']
    else:
        architecture = architecture or 'gru'
        source_normalization = source_normalization or 'pooled'
        if architecture == 'gru':
            config['hidden'] = hidden
    if architecture == 'history-ctc' and unit != 'ipa':
        raise ValueError('History CTC supports IPA only')
    if freeze_visual and (architecture != 'history-ctc' or previous is None):
        raise ValueError('Freezing visual parameters requires an initialized history-ctc model')
    history = architecture == 'history-ctc'
    items = _load_items(selected, unit, alphabet, geometry, bool(span_weight or span_warmup_steps),
                        with_support=history)
    seconds = sum(item['seconds'] for item in items)
    reading_seconds = seconds + len(items) * prompt_overhead_seconds
    # DEFENSE: measured video/motion duration can exceed a requested reading plan.
    if base and reading_seconds > budget_seconds + 1e-5:
        raise ValueError(f'Calibration time budget exceeded: {reading_seconds:.3f}s > {budget_seconds:.3f}s')
    model = build_mandarin_model(architecture, config)
    cfg = model.config
    stats = _statistics(items)
    if previous:
        if add_history:
            missing, unexpected = model.load_state_dict(previous['model'], strict=False)
            expected = {f'history_ctc.{key}' for key in model.history_ctc.state_dict()}
            if set(missing) != expected or unexpected:
                raise ValueError('Expected a complete visual temporal checkpoint when adding IPA history')
        else:
            model.load_state_dict(previous['model'], strict=True)
        old_stats = {k: v.numpy() if isinstance(v, torch.Tensor) else v
                     for k, v in previous['stats'].items()}
        if source_normalization == 'speaker':
            # Source recordings were centered on their own speaker. Personal
            # readings must establish that same coordinate system, without the
            # affine rebase that would undo removal of the new speaker's offset.
            # DEFENSE: pooled source statistics are not the training coordinates
            # of a model explicitly trained with per-speaker normalization.
            if base and normalization != 'speaker':
                raise ValueError('Speaker-normalized source requires speaker normalization at calibration')
        elif not base or normalization == 'speaker':
            _rebase_normalization(model, old_stats, stats)
        else:
            stats = old_stats
    speaker_stats = ({speaker: _statistics([item for item in items if item['row']['speaker'] == speaker])
                      for speaker in {r['speaker'] for r in selected}}
                     if not base and source_normalization == 'speaker' else {})
    for item in items:
        item['stats'] = speaker_stats.get(item['row']['speaker'], stats)
    personal_reading_ids = ([r['id'] for r in selected] if base else
                           previous.get('normalization_reading_ids') if previous else None)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    model.train()
    if freeze_visual:
        for visual in (model.project, model.temporal, model.head):
            visual.requires_grad_(False).eval()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=.0001)

    def checkpoint_state(completed_steps):
        schema = HISTORY_CHECKPOINT_SCHEMA if isinstance(model, HistoryTemporalCTC) else CTC_CHECKPOINT_SCHEMA
        return dict(schema=schema, model=model.state_dict(),
            config=asdict(cfg), architecture=architecture, source_normalization=source_normalization,
            unit=unit, symbols=alphabet, label_version=label_version(unit),
            geometry_identity=geometry,
            stats={k: torch.from_numpy(v.copy()) if isinstance(v, np.ndarray) else v
                   for k, v in stats.items()}, frame_rate=geometry['frame_rate'],
            training_ids=[r['id'] for r in selected], manifest_sha256=sha256(manifest),
            base_sha256=sha256(base) if base else None,
            initializer_sha256=sha256(initialize) if initialize else None,
            completed_steps=completed_steps, freeze_visual=freeze_visual,
            **({'normalization_reading_ids': personal_reading_ids}
               if personal_reading_ids is not None else {}))

    def persist(name, completed_steps):
        state = checkpoint_state(completed_steps)
        temporary = out / (name + '.tmp.pt')
        torch.save(state, temporary)
        temporary.replace(out / (name + '.pt'))
        return state

    trace = []
    for step in range(1, steps + 1):
        picked = rng.choice(len(items), size=min(batch_size, len(items)), replace=False)
        batch_items = [items[int(i)] for i in picked]
        pairs = [(item['raw'], item['target'], item['stats']) for item in batch_items]
        observed = [item['observed'] for item in batch_items] if history else None
        optimizer.zero_grad(set_to_none=True)
        warmup = step <= span_warmup_steps
        whole_loss = None if warmup else _loss(model, _batch(pairs, augment, observed))
        short_loss = None
        if span_weight or warmup:
            chosen = [(item, int(rng.integers(len(item['spans'])))) for item in batch_items for _ in range(2)]
            short = [(*item['spans'][i], item['stats']) for item, i in chosen]
            short_support = [item['span_observations'][i] for item, i in chosen] if history else None
            short_loss = _loss(model, _batch(short, augment, short_support))
        # Short known intervals teach local emissions without first discovering
        # a long sentence alignment. The later objective restores sequence context.
        loss = short_loss if warmup else whole_loss
        if span_weight and not warmup:
            loss = loss + span_weight * short_loss
        # DEFENSE: incompatible external labels or a diverging optimizer can
        # produce nonfinite CTC; persisting those weights would misreport success.
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite CTC loss at update {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == steps:
            record = dict(step=step, sentence_ctc=None if whole_loss is None else float(whole_loss.detach()),
                span_ctc=None if short_loss is None else float(short_loss.detach()),
                seconds=time.perf_counter() - started)
            trace.append(record)
            print(json.dumps(record), flush=True)
            write_jsonl(out / 'trace.jsonl', trace)
        # DEFENSE: a measured memory-limit kill interrupted this CPU workload. One atomic
        # rolling checkpoint bounds lost work without accumulating model copies.
        if step % 100 == 0:
            persist('latest', step)
    write_jsonl(out / 'trace.jsonl', trace)
    state = persist('checkpoint', steps)
    persist('latest', steps)
    report = dict(unit=unit, architecture=architecture, source_normalization=source_normalization,
        geometry_identity=geometry, records=len(items),
        training_ids=state['training_ids'], speakers=sorted({r['speaker'] for r in selected}),
        steps=steps, batch_size=batch_size, learning_rate=lr, seed=seed,
        span_weight=span_weight, span_warmup_steps=span_warmup_steps,
        parameters=sum(p.numel() for p in model.parameters()),
        freeze_visual=freeze_visual,
        recorded_seconds=seconds, prompt_overhead_seconds=len(items)*prompt_overhead_seconds,
        total_calibration_seconds=reading_seconds if base else None,
        budget_seconds=budget_seconds if base else None,
        normalization=normalization if base else 'training-only',
        manifest_sha256=state['manifest_sha256'], base_sha256=state['base_sha256'],
        checkpoint_sha256=sha256(out / 'checkpoint.pt'),
        training_seconds=time.perf_counter()-started,
        input='identified 3D motion representation and time derivatives only; no query labels, audio, or boundaries')
    save_json(out / 'run.json', report)
    return report


@torch.inference_mode()
def predict(manifest, checkpoint, output, split=None, beam=64, top_n=8, window_seconds=None):
    rows = read_jsonl(manifest)
    if split:
        rows = [r for r in rows if r['split'] == split]
    # DEFENSE: empty external query selections are not successful evaluations.
    if not rows or beam < 1 or top_n < 1:
        raise ValueError('Nonempty query selection and positive beam sizes required')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    # DEFENSE: external window controls must produce a finite, nonempty frame
    # window; rounding a sub-frame duration to zero prevents meaningful inference.
    if window_seconds is not None and (not np.isfinite(window_seconds) or
            round(window_seconds * state['frame_rate']) < 1):
        raise ValueError('Prediction window must contain at least one frame')
    # DEFENSE: English recognizer checkpoints use a different pronunciation contract.
    architecture = checkpoint_architecture(state)
    alphabet, unit = state['symbols'], state['unit']
    if architecture == 'history-ctc' and (unit != 'ipa' or alphabet != symbols('ipa')):
        raise ValueError('History CTC checkpoint requires the matching IPA inventory')
    model = build_mandarin_model(architecture, state['config'])
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    stats = {k: v.numpy() if isinstance(v, torch.Tensor) else v for k, v in state['stats'].items()}
    history = isinstance(model, HistoryTemporalCTC)
    decoder = None if history else PronunciationDecoder(unit, alphabet, beam)
    out = Path(output)
    (out / 'posteriors').mkdir(parents=True, exist_ok=True)
    predictions, mapping = [], {}
    started = time.perf_counter()
    for row in rows:
        raw, times, identity = load_observation(row)
        # DEFENSE: the inference CLI accepts external caches from any extractor.
        if identity != state['geometry_identity']:
            raise ValueError(f'Geometry identity mismatch: {row["id"]}')
        inputs = torch.from_numpy(features(raw, stats))[None]
        readout = model.encode if history else model
        support = observation_support(row, times) if history else None
        if support is not None:
            support_tensor = torch.from_numpy(support)[None, :, None]
            # A difference uses the original previous camera frame even when
            # its current sample is first in an overlapping prediction window.
            inputs[:, 1:, inputs.shape[-1] // 2:].masked_fill_(~support_tensor[:, :-1], 0.)
            inputs = torch.cat((inputs, support_tensor.to(inputs.dtype)), dim=-1)

            def readout(packed, lengths):
                encoded, observed = model.encode_with_support(packed[..., :-1], lengths, packed[..., -1].bool())
                return torch.cat((encoded, observed[..., None].to(encoded.dtype)), dim=-1)

        if window_seconds is None:
            observed = readout(inputs, torch.tensor([len(raw)]))
        else:
            from .mandarin_phone_transfer import windowed_logits
            observed = windowed_logits(readout, inputs, round(window_seconds * state['frame_rate']))
        opaque = str(uuid.uuid5(uuid.NAMESPACE_URL, 'lip3d-mandarin:' + row['id']))
        filename = hashlib.sha256(row['id'].encode()).hexdigest()[:16] + '.npz'
        posterior = out / 'posteriors' / filename
        if history:
            from .ipa_evidence import save_history_posterior

            supported = None
            if support is not None:
                supported = observed[0, :, -1].bool()
                observed = observed[..., :-1]
            distribution = model.distribution(observed[0], model.head(observed)[0], supported)
            shortlist = distribution.decode(beam, top_n)
            mass_log = logadd(*(item.log_probability for item in shortlist))
            mass = float(np.exp(mass_log))
            candidates = []
            for item in shortlist:
                tokens = [alphabet[i] for i in item.tokens]
                candidates.append(dict(tokens=tokens, ipa=' '.join(tokens), log_probability=item.log_probability,
                                       conditional_probability=float(np.exp(item.log_probability - mass_log))))
            greedy = [alphabet[i] for i in distribution.greedy_tokens()]
            save_history_posterior(posterior, distribution, alphabet, times, opaque)
        else:
            log_probs = observed.log_softmax(-1)[0].numpy()
            np.savez_compressed(posterior, log_probs=log_probs, symbols=np.asarray(alphabet), timestamps=times)
            # Export the greedy path independently of finite-beam search.
            candidates, mass = decoder.decode(log_probs, top_n)
            greedy = [alphabet[i] for i in collapse(log_probs.argmax(-1).tolist())]
        payload = dict(schema='lip3d.mandarin-posterior.v1', id=opaque, unit=unit,
            label_version=state['label_version'],
            tone_policy=('lexical dictionary tones modeled' if unit == 'tonal_syllable'
                         else 'tones unobserved; infer only from linguistic context'),
            alphabet='Mandarin Hanyu Pinyin; v means ü; I/F are initial/final units',
            candidates=candidates, retained_sequence_probability_mass=mass,
            greedy_tokens=greedy, greedy_pinyin=tokens_to_pinyin(greedy, unit),
            probability_semantics='CTC sequence probabilities; conditional weights are not measured correctness')
        if unit == 'arpabet_transfer_v1':
            from .mandarin_phone_transfer import POLICY
            payload.update(pronunciation_policy=POLICY,
                alphabet='ARPABET transfer code; Pinyin option groups preserve unresolved Mandarin distinctions',
                probability_semantics='CTC probabilities of distinct transfer-code sequences; no probability assigned among aliased Pinyin spellings')
        elif unit == 'ipa':
            from .ipa_evidence import HISTORY_PROBABILITY_SEMANTICS, ipa_evidence_payload, unsupported_ranges
            from .phone_units import IPA_POLICY
            if history:
                payload.update(schema='lip3d.ipa-history-evidence.v1',
                    alphabet='International Phonetic Alphabet (IPA) segments',
                    probability_semantics=HISTORY_PROBABILITY_SEMANTICS)
                if supported is not None:
                    payload['frames_without_visual_support'] = unsupported_ranges(supported.numpy(), times)
            else:
                payload.update(ipa_evidence_payload(log_probs, alphabet, times, opaque))
            payload['pronunciation_policy'] = IPA_POLICY
            del payload['greedy_pinyin']
        save_json(out / 'blind_payloads' / (opaque + '.json'), payload)
        predictions.append(dict(id=row['id'], unit=unit, tokens=candidates[0]['tokens'],
            **({'ipa': candidates[0]['ipa']} if unit == 'ipa' else {'pinyin': candidates[0]['pinyin']}),
            greedy_tokens=greedy,
            posterior='posteriors/' + filename, blind_payload='blind_payloads/' + opaque + '.json'))
        mapping[opaque] = row['id']
    write_jsonl(out / 'predictions.jsonl', predictions)
    save_json(out / 'private_id_map.json', mapping)
    save_json(out / 'run.json', dict(records=len(rows), seconds=time.perf_counter()-started,
        checkpoint_sha256=sha256(checkpoint), manifest_sha256=sha256(manifest),
        beam=beam, top_n=top_n, window_seconds=window_seconds,
        query_input_fields=['id', 'features', 'mesh_features (optional)']))


def evaluate(manifest, predictions, output, unit='ipa'):
    """Score pronunciation outputs separately from the end-to-end Chinese text score."""
    from .mandarin import text_tokens
    from .metrics import corpus_metric
    references = read_jsonl(manifest)
    inferred = {row['id']: row for row in read_jsonl(predictions)}
    ids = {row['id'] for row in references}
    # DEFENSE: an empty reference set or unexpected prediction IDs cannot define
    # the same announced benchmark denominator.
    if not references or set(inferred) - ids:
        raise ValueError('Nonempty references and matching prediction IDs required')
    # DEFENSE: initial/final and complete-syllable errors have different units.
    if any(row['unit'] != unit for row in inferred.values()):
        raise ValueError('Prediction pronunciation unit mismatch')
    syllables, units, greedy, lengths = [], [], [], []
    for row in references:
        result = inferred.get(row['id'], dict(pinyin=[], tokens=[], greedy_tokens=[]))
        expected_units = text_tokens(row['text'], unit)
        units.append((expected_units, result['tokens']))
        greedy.append((expected_units, result['greedy_tokens']))
        length = dict(id=row['id'], reference_units=len(expected_units),
                      predicted_units=len(result['tokens']), greedy_units=len(result['greedy_tokens']))
        if unit != 'ipa':
            expected_syllables = text_tokens(row['text'], 'syllable')
            predicted_syllables = [s.rstrip('12345') for s in result['pinyin']]
            syllables.append((expected_syllables, predicted_syllables))
            length.update(reference_syllables=len(expected_syllables), predicted_syllables=len(predicted_syllables))
        lengths.append(length)
    report = dict(unit=unit,
        unit_error=corpus_metric(units), unconstrained_greedy_unit_error=corpus_metric(greedy),
        missing_predictions=len(ids - set(inferred)), lengths=lengths,
        manifest_sha256=sha256(manifest), predictions_sha256=sha256(predictions),
        interpretation='Pronunciation diagnostics only; use blind decoded text to assess end-to-end CER')
    if unit == 'ipa':
        from .phone_units import IPA_POLICY
        report.update(phone_error=report['unit_error'], unit_semantics=IPA_POLICY)
    else:
        report['syllable_error'] = corpus_metric(syllables)
    if unit == 'arpabet_transfer_v1':
        report['unit_semantics'] = 'Approximate ARPABET transfer codes; not exact Mandarin phonemes'
        report['syllable_semantics'] = 'Scores first displayed alias; blind text decoding must also receive pinyin_options'
    save_json(output, report)
    return {key: value for key, value in report.items() if key != 'lengths'}

