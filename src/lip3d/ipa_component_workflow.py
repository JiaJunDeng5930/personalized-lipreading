"""Import, personalize and run the video-conditioned IPA syllable decoder."""

from __future__ import annotations

from hashlib import sha256 as hash_bytes
import json
from math import expm1, isfinite
from pathlib import Path

import numpy as np
import torch

from .common import read_jsonl, sha256, write_jsonl
from .ipa_component_decoder import IPAComponentDecoder, PairedPronunciationDistribution, PronunciationDistribution
from .ipa_syllable_search import SyllableInventory
from .visual_ctc_workflow import CHECKPOINT_SCHEMA, VisualCTC, _load, _save


SCHEMA = 'lip3d.ipa-component.v1'
PERSONAL = 'lip3d.ipa-component-personal.v1'
EVIDENCE = 'lip3d.ipa-component-evidence.v1'
DUAL_VIEW = 'equal-log-pool-per-syllable'


def import_checkpoint(backbone, adapter, tokens, stem, output, known=None):
    """Compile a numeric Mandarin pronunciation map for an existing visual readout."""
    from .mandarin import pronunciation
    from .phone_units import syllable_phones

    paths = [backbone, adapter, tokens, stem] + ([known] if known else [])
    if Path(output).resolve() in {Path(p).resolve() for p in paths}:
        raise ValueError('Use a separate output for the imported model')
    vocab = ['<blank>', *(line.split()[0] for line in Path(tokens).read_text().splitlines()), '<eos>']
    if len(set(vocab)) != len(vocab):
        raise ValueError('Expected distinct vocabulary entries')
    values, rows, glyphs = [], [], {}
    for index, piece in enumerate(vocab):
        glyph = piece.removeprefix('▁')
        if len(glyph) != 1 or not '\u4e00' <= glyph <= '\u9fff':
            continue
        try:
            phones = syllable_phones(pronunciation(glyph)[0]['pinyin'])
        except (KeyError, ValueError):
            continue
        if phones:
            component = len(rows)
            rows.append(index)
            values.append(tuple(phones))
            glyphs.setdefault(glyph, {})['prefixed' if piece.startswith('▁') else 'plain'] = component
    groups = sorted(set(values))
    inventory = SyllableInventory(groups)
    fitted = _load(adapter)
    if (fitted.get('prefix_blocks') != 6 or fitted.get('model_family', 'visper') != 'visper'
            or not fitted.get('weights')):
        raise ValueError('Expected a ViSpeR adapter with six frozen visual blocks')
    source = _load(backbone)
    raw = source.get('state_dict', source)
    embedding = raw.get('decoder.embed.0.weight', raw.get('model.decoder.embed.0.weight'))
    if embedding is None or tuple(embedding.shape) != (len(vocab), 768):
        raise ValueError('Visual decoder vocabulary and embedding disagree')
    known_ids, speaker = [], None
    if known is not None:
        support = read_jsonl(known)
        known_ids = [r['id'] for r in support]
        speakers = {r['speaker'] for r in support}
        if (not support or len(speakers) != 1 or len(set(known_ids)) != len(known_ids)
                or set(known_ids) != set(fitted['trained_ids'])):
            raise ValueError('The personal adapter must name exactly the supplied known readings')
        speaker = speakers.pop()
    checkpoint = dict(schema=SCHEMA, backbone=sha256(backbone), stem=sha256(stem), adapter=sha256(adapter),
                      groups=groups, component_ids=torch.tensor(rows), groups_for_rows=torch.tensor(
                          [inventory.ids[phones] for phones in values]), calibration_glyphs=glyphs,
                      initial=[vocab.index(k) for k in ('<eos>', '<zh>', '▁')],
                      frame_blanks=[vocab.index(k) for k in ('<blank>', '<zh>', '▁', '<eos>', '<unk>')],
                      fitted=fitted['weights'], convolutions=fitted.get('source_convolutions', {}),
                      encoder_base=fitted.get('source_encoder_base', {}),
                      training_ids=fitted['trained_ids'], speaker=speaker, known=known_ids)
    _save(output, lambda f: torch.save(checkpoint, f))
    return dict(checkpoint=str(output), syllables=len(groups), components=len(rows), speaker=speaker)


def _prefix(weights, prefix):
    return {key.removeprefix(prefix): value for key, value in weights.items() if key.startswith(prefix)}


def fold(parameters):
    result = dict(parameters)
    for name in list(parameters):
        if name.endswith('.down.weight'):
            root = name.removesuffix('.down.weight')
            result[root + '.weight'] = result[root + '.weight'] + result.pop(
                root + '.up.weight') @ result.pop(name)
    return result


def project_rows(parameters, prefix, base, fitted, name, indices):
    for suffix in ('weight', 'bias'):
        parameters[prefix + '.' + suffix] = base[name + '.' + suffix].index_select(0, indices)
    if name + '.down.weight' in fitted:
        parameters[prefix + '.down.weight'] = fitted[name + '.down.weight']
        parameters[prefix + '.up.weight'] = fitted[name + '.up.weight'].index_select(0, indices)


class ComponentModel:
    def __init__(self, backbone, model, personal=None, training=False, *, load_visual=True):
        source = _load(model)
        if source.get('schema') != SCHEMA or source['backbone'] != sha256(backbone):
            raise ValueError('The IPA model requires its original visual backbone')
        self.identity = dict(schema=EVIDENCE, model=sha256(model), backbone=source['backbone'])
        self.source = source
        self.inventory = SyllableInventory(source['groups'])
        self.speaker, self.known = source['speaker'], set(source['known'])
        raw = _load(backbone)
        base = {k.removeprefix('model.'): v for k, v in raw.get('state_dict', raw).items()}
        fitted = source['fitted']
        self.encoder_parameters = _prefix({**base, **fitted, **source.get('encoder_base', {}), **source['convolutions']}, 'encoder.')
        body = _prefix({**base, **fitted}, 'decoder.')
        body = {k: v for k, v in body.items() if k.startswith(('decoders.', 'after_norm.'))}
        rows = source['component_ids']
        start = torch.tensor(source['initial'])
        blanks = torch.tensor(source['frame_blanks'])
        body['component_embedding'] = base['decoder.embed.0.weight'][rows]
        body['initial_embedding'] = base['decoder.embed.0.weight'][start]
        project_rows(body, 'output_layer', base, fitted, 'decoder.output_layer',
                     torch.cat((rows, start[[0, 2]])))
        project_rows(body, 'frame_layer', base, fitted, 'ctc.ctc_lo', torch.cat((rows, blanks)))
        components = source['groups_for_rows']
        frame_groups = torch.cat((components + 1, torch.zeros(len(blanks), dtype=torch.long)))
        if personal is not None:
            speaker = _load(personal)
            if (self.speaker is not None or speaker.get('schema') != PERSONAL
                    or speaker.get('source') != self.identity['model']):
                raise ValueError('The personal IPA parameters belong to a different base')
            self.speaker, self.known = speaker['speaker'], set(speaker['known'])
            self.identity['personal'] = sha256(personal)
            for state, key in ((body, 'decoder'), (self.encoder_parameters, 'encoder')):
                updates = speaker[key]
                if any(k not in state or state[k].shape != v.shape for k, v in updates.items()):
                    raise ValueError('Incompatible personal parameter dimensions')
                state.update(updates)
        self.decoder_parameters = body
        self.decoder = IPAComponentDecoder(body if training else fold(body), components, frame_groups)
        if not load_visual:
            # A saved posterior already contains the encoded video. Do not fold or
            # materialize the visual trunk a second time to score its IPA sequences.
            del self.encoder_parameters
            return
        from .phone_units import phone_symbols
        visual_weights = self.encoder_parameters
        if training:
            # Calibration caches only blocks 0 through 5 in the frozen pass.
            # The differentiable upper blocks read the unfused parameters.
            visual_weights = {k: v for k, v in visual_weights.items()
                              if not k.endswith(('.down.weight', '.up.weight'))
                              or not k.startswith('encoders.') or int(k.split('.')[1]) < 6}
        self.visual = VisualCTC.from_parameters(dict(
            schema=CHECKPOINT_SCHEMA, stem_sha256=source['stem'], float16_boundaries=(6, 13),
            symbols=phone_symbols(), encoder=fold(visual_weights),
            head={k: fitted[k] for k in ('ipa_head.weight', 'ipa_head.bias')}))

    def observe(self, row, block_size):
        features, visible, clock = self.visual.observations(row['observations'])
        hidden = self.visual.encode(features, visible, block_size)
        return hidden, visible, clock

    def distribution(self, hidden, visible):
        return PronunciationDistribution(self.decoder, self.inventory, torch.from_numpy(hidden),
                                         torch.from_numpy(visible), ctc_weight=.30)


def _queries(manifest, known):
    rows = read_jsonl(manifest)
    ids = [r['id'] for r in rows]
    if (not rows or len(set(ids)) != len(ids) or known.intersection(ids)
            or any({'ipa', 'ipa_variants', 'text', 'audio', 'syllables'} & r.keys() for r in rows)):
        raise ValueError('Supply unique video queries separate from calibration')
    return rows


def _video_digest(row):
    with np.load(row['observations'], allow_pickle=False) as archive:
        return json.loads(archive['metadata'].item()).get('video_sha256')


def _available_views(row, alternate):
    if alternate is None:
        if row.get('status') == 'failed':
            raise ValueError(row.get('error', 'Capture failed'))
        return [row], {}
    if row.get('speaker') != alternate.get('speaker'):
        raise ValueError('The two views name different speakers')
    detail = dict(primary_status=row.get('status', 'ok'), alternate_status=alternate.get('status', 'ok'))
    available = [r for r in (row, alternate) if r.get('status') != 'failed']
    if not available:
        raise ValueError('Both views failed to capture the mouth')
    digests = [_video_digest(r) for r in available]
    declared = [r['video_sha256'] for r in (row, alternate) if r.get('video_sha256')]
    if (len(available) == 2 or declared) and (not all(digests) or len(set(digests + declared)) != 1):
        raise ValueError('The two sets of observations must come from the same video')
    return available, detail


@torch.inference_mode()
def predict(manifest, backbone, model, output, personal=None, beam=8, top=8, block_size=128, alternate_manifest=None):
    if min(beam, top, block_size) < 1:
        raise ValueError('Expected positive search and block sizes')
    recognizer = ComponentModel(backbone, model, personal)
    rows = _queries(manifest, recognizer.known)
    alternates = {}
    if alternate_manifest:
        alternates = {r['id']: r for r in _queries(alternate_manifest, recognizer.known)}
        if {r['id'] for r in rows} != alternates.keys():
            raise ValueError('Both views must list every recording')
    output = Path(output)
    predictions = []
    for row in rows:
        identifier = row['id']
        try:
            if recognizer.speaker is not None and row.get('speaker') != recognizer.speaker:
                raise ValueError('Query speaker differs from the personal checkpoint')
            views, detail = _available_views(row, alternates.get(identifier))
            hidden, visible, clock = recognizer.observe(views[0], block_size)
            dist = recognizer.distribution(hidden, visible)
            evidence = dict(hidden=hidden, visible=visible, timestamps=clock)
            identity = recognizer.identity.copy()
            if len(views) == 2:
                h, v, t = recognizer.observe(views[1], block_size)
                dist = PairedPronunciationDistribution(dist, recognizer.distribution(h, v))
                evidence.update(alternate_hidden=h, alternate_visible=v, alternate_timestamps=t)
                identity['pooling'] = DUAL_VIEW
            candidates = dist.candidates(beam, top)
            log_mass = np.logaddexp.reduce([c['log_probability'] for c in candidates])
            metadata = json.dumps(identity, sort_keys=True)
            fingerprint = hash_bytes(metadata.encode())
            fingerprint.update(identifier.encode())
            for array in evidence.values():
                fingerprint.update(array.tobytes())
            posterior = output / 'posteriors' / (fingerprint.hexdigest() + '.npz')
            _save(posterior, lambda f: np.savez_compressed(f, **evidence, metadata=metadata))
            predictions.append(dict(id=identifier, status='ok', posterior=str(posterior.resolve()),
                                    candidates=candidates, omitted_probability=max(0., -expm1(log_mass)), **detail))
        except (ValueError, OSError, KeyError) as error:
            predictions.append(dict(id=identifier, status='failed', error=str(error)))
    write_jsonl(output / 'predictions.jsonl', predictions)
    return dict(recordings=len(rows), failed=sum(row['status'] != 'ok' for row in predictions))


@torch.inference_mode()
def score(posterior, backbone, model, units, personal=None):
    recognizer = ComponentModel(backbone, model, personal, load_visual=False)
    with np.load(posterior, allow_pickle=False) as archive:
        identity = json.loads(archive['metadata'].item())
        pooling = identity.pop('pooling', None)
        if identity != recognizer.identity or pooling not in (None, DUAL_VIEW):
            raise ValueError('The posterior and IPA checkpoints differ')
        views = []
        for prefix in (('', 'alternate_') if pooling else ('',)):
            hidden, visible, times = (archive[prefix + name] for name in ('hidden', 'visible', 'timestamps'))
            if (times.ndim != 1 or hidden.shape != (len(times), recognizer.decoder.width) or visible.dtype != bool
                    or visible.shape != times.shape or not visible.any() or not np.isfinite(hidden).all()
                    or not np.isfinite(times).all() or (np.diff(times) <= 0).any()):
                raise ValueError('Invalid video posterior')
            views.append(recognizer.distribution(hidden, visible))
    dist = PairedPronunciationDistribution(*views) if pooling else views[0]
    result = dist.sequence_log_probability(units)
    return dict(ipa=units, log_probability=result if isfinite(result) else None)
