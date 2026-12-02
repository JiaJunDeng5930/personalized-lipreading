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


def _matching_queries(path, rows, known):
    if not path:
        return {}
    extra = {r['id']: r for r in _queries(path, known)}
    if {r['id'] for r in rows} != extra.keys():
        raise ValueError('Every view must list the same recordings')
    return extra


def _check_independent_recording(row, alternate, secondary):
    records = [r for r in (row, alternate, secondary) if r is not None]
    if len({r.get('speaker') for r in records}) != 1:
        raise ValueError('The visual encoders name different speakers')
    digests = {r['video_sha256'] for r in records if r.get('video_sha256')}
    for r in (row, alternate):
        if r is not None and r.get('status') != 'failed':
            digests.add(_video_digest(r))
    if len(digests) != 1 or None in digests:
        raise ValueError('The two visual encoders must observe the same raw recording')


@torch.inference_mode()
def predict(manifest, backbone, model, output, personal=None, beam=8, top=8, block_size=128, alternate_manifest=None,
            cnvsrc_model=None, cnvsrc_manifest=None, cnvsrc_personal=None, calibration_readings=None):
    if min(beam, top, block_size) < 1:
        raise ValueError('Expected positive search and block sizes')
    if bool(cnvsrc_model) != bool(cnvsrc_manifest) or (cnvsrc_personal and not cnvsrc_model):
        raise ValueError('Supply a CNVSRC model and its encoded query manifest together')
    if calibration_readings and (not personal or (cnvsrc_model and not cnvsrc_personal)):
        raise ValueError('Calibration-weighted prediction requires the fitted personal readouts')
    recognizer = ComponentModel(backbone, model, personal)
    secondary = None
    if cnvsrc_model:
        from .cnvsrc_ipa import CNVSRCReadout
        secondary = CNVSRCReadout(cnvsrc_model, cnvsrc_personal)
        if recognizer.inventory.groups != secondary.inventory.groups:
            raise ValueError('The two encoders require the same IPA syllables')
    known = recognizer.known | (secondary.known if secondary else set())
    shared = shared_secondary = coverage = None
    if calibration_readings:
        from .ipa_syllable_workflow import known_syllables
        readings = read_jsonl(calibration_readings)
        ids = {r['id'] for r in readings}
        if (not readings or len(ids) != len(readings) or ids != recognizer.known
                or any(r.get('speaker') != recognizer.speaker for r in readings)
                or (secondary and (secondary.known != ids or secondary.speaker != recognizer.speaker))):
            raise ValueError('Supply the known readings used to fit these personal readouts')
        counts = np.zeros(len(recognizer.inventory.groups), dtype=np.int64)
        for reading in readings:
            np.add.at(counts, known_syllables(reading, recognizer.inventory), 1)
        coverage = dict(method='known-syllable-counts-v1', manifest=sha256(calibration_readings),
                        counts=counts.tolist())
        shared = ComponentModel(backbone, model)
        if secondary:
            shared_secondary = CNVSRCReadout(cnvsrc_model)
    rows = _queries(manifest, known)
    alternates = _matching_queries(alternate_manifest, rows, known)
    independently_encoded = _matching_queries(cnvsrc_manifest, rows, known)
    output = Path(output)
    predictions = []
    for row in rows:
        identifier = row['id']
        try:
            if any(s is not None and row.get('speaker') != s for s in
                   (recognizer.speaker, secondary.speaker if secondary else None)):
                raise ValueError('Query speaker differs from the personal checkpoint')
            alternate = alternates.get(identifier)
            independent = independently_encoded.get(identifier)
            no_primary = (row.get('status') == 'failed' and
                          (alternate is None or alternate.get('status') == 'failed'))
            if independent is not None:
                _check_independent_recording(row, alternate, independent)
            evidence, detail = {}, {}
            identity = recognizer.identity.copy()
            if not no_primary or secondary is None:
                views, detail = _available_views(row, alternate)
                for i, view in enumerate(views):
                    h, v, t = recognizer.observe(view, block_size)
                    prefix = 'alternate_' if i else ''
                    evidence.update({prefix + 'hidden': h, prefix + 'visible': v, prefix + 'timestamps': t})
                    if shared is not None:
                        shared_hidden, shared_visible, shared_times = shared.observe(view, block_size)
                        if not np.array_equal(v, shared_visible) or not np.array_equal(t, shared_times):
                            raise ValueError('Shared and personal observations have different frame times')
                        evidence['shared_' + prefix + 'hidden'] = shared_hidden
                if len(views) == 2:
                    identity['pooling'] = DUAL_VIEW
            if independent is not None:
                detail['primary_status'] = row.get('status', 'ok')
                if alternate is not None:
                    detail['alternate_status'] = alternate.get('status', 'ok')
                detail['cnvsrc_status'] = independent.get('status', 'ok')
                identity['cnvsrc'] = dict(checkpoint=secondary.identity, has_primary='hidden' in evidence,
                                          available=detail['cnvsrc_status'] != 'failed')
                if detail['cnvsrc_status'] != 'failed':
                    h, v, t = secondary.observe(independent)
                    evidence.update(cnvsrc_hidden=h, cnvsrc_visible=v, cnvsrc_timestamps=t)
            if not evidence:
                raise ValueError('All visual observations failed')
            dist = _recording_distribution(evidence, recognizer, secondary, identity)
            if coverage is not None:
                source_dist = _recording_distribution(evidence, shared, shared_secondary, identity, shared=True)
                dist = PairedPronunciationDistribution.from_calibration_counts(source_dist, dist, coverage['counts'])
                identity['calibration_pooling'] = coverage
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


def _saved_view(archive, prefix, recognizer, shared=False):
    hidden = archive[('shared_' if shared else '') + prefix + 'hidden']
    visible, times = archive[prefix + 'visible'], archive[prefix + 'timestamps']
    if (times.ndim != 1 or hidden.shape != (len(times), recognizer.decoder.width) or visible.dtype != bool
            or visible.shape != times.shape or not visible.any() or not np.isfinite(hidden).all()
            or not np.isfinite(times).all() or (np.diff(times) <= 0).any()):
        raise ValueError('Invalid video posterior')
    return recognizer.distribution(hidden, visible)


def _recording_distribution(archive, recognizer, secondary, identity, shared=False):
    independent = identity.get('cnvsrc')
    dist = None
    if independent is None or independent['has_primary']:
        dist = _saved_view(archive, '', recognizer, shared)
        if identity.get('pooling'):
            dist = PairedPronunciationDistribution(dist, _saved_view(archive, 'alternate_', recognizer, shared))
    if independent is not None and independent['available']:
        other = _saved_view(archive, 'cnvsrc_', secondary)
        dist = PairedPronunciationDistribution(dist, other, .35) if dist is not None else other
    if dist is None:
        raise ValueError('The posterior contains no visual observations')
    return dist


@torch.inference_mode()
def score(posterior, backbone, model, units, personal=None, cnvsrc_model=None, cnvsrc_personal=None):
    recognizer = ComponentModel(backbone, model, personal, load_visual=False)
    with np.load(posterior, allow_pickle=False) as archive:
        identity = json.loads(archive['metadata'].item())
        independent = identity.get('cnvsrc')
        coverage = identity.get('calibration_pooling')
        checkpoints = {k: v for k, v in identity.items() if k not in ('pooling', 'cnvsrc', 'calibration_pooling')}
        if checkpoints != recognizer.identity or identity.get('pooling') not in (None, DUAL_VIEW):
            raise ValueError('The posterior and IPA checkpoints differ')
        if bool(independent) != bool(cnvsrc_model) or (cnvsrc_personal and not cnvsrc_model):
            raise ValueError('Supply the visual readouts recorded with this posterior')
        secondary = None
        if independent is not None:
            from .cnvsrc_ipa import CNVSRCReadout
            secondary = CNVSRCReadout(cnvsrc_model, cnvsrc_personal)
            if independent['checkpoint'] != secondary.identity:
                raise ValueError('The posterior and CNVSRC checkpoints differ')
        dist = _recording_distribution(archive, recognizer, secondary, identity)
        if coverage is not None:
            if coverage.get('method') != 'known-syllable-counts-v1' or not personal:
                raise ValueError('Unrecognized calibration pooling or missing personal checkpoint')
            shared = ComponentModel(backbone, model, load_visual=False)
            shared_secondary = CNVSRCReadout(cnvsrc_model) if secondary else None
            source_dist = _recording_distribution(archive, shared, shared_secondary, identity, shared=True)
            dist = PairedPronunciationDistribution.from_calibration_counts(source_dist, dist, coverage['counts'])
    result = dist.sequence_log_probability(units)
    return dict(ipa=units, log_probability=result if isfinite(result) else None)
