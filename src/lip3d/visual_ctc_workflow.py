"""Import, personalize and run a direct video-to-IPA CTC encoder."""

from __future__ import annotations

from hashlib import sha256 as hash_bytes
import json
from math import expm1, isfinite
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from .common import read_jsonl, sha256, write_jsonl
from .ctc import ctc_sequence_logprobs, log_softmax, prefix_beam_search
from .duration_graph import timeline
from .ipa_evidence import validate_ipa_distribution
from .visual_ctc_encoder import encode_appearance, linear


CHECKPOINT_SCHEMA = 'lip3d.visual-ctc.v1'
PERSONAL_SCHEMA = 'lip3d.visual-ctc-personal.v1'


def _save(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        partial = Path(temporary.name)
        try:
            write(temporary)
            temporary.close()
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)


def _load(path):
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def _tensors(values):
    return {name: value.detach().numpy() for name, value in values.items()}


def import_checkpoint(visual, adapter, stem, output, ipa=None, blank_bias_offset=0.,
                      float16_boundaries=()):
    """Combine the archived ViSpeR weights and their direct IPA readout."""
    from .phone_units import IPA_VERSION, phone_symbols

    if not isfinite(blank_bias_offset):
        raise ValueError('The imported blank bias offset must be finite')
    visual_state = _load(visual)
    state = {key.removeprefix('model.'): value
             for key, value in visual_state.get('state_dict', visual_state).items()
             if key.removeprefix('model.').startswith('encoder.')}
    trained = _load(adapter)
    for group in ('weights', 'source_encoder_base', 'source_convolutions'):
        state.update(trained.get(group, {}))
    if ipa is not None:
        state.update(_load(ipa))
    encoder = {}
    for key, value in state.items():
        if key.startswith('encoder.') and not key.endswith('num_batches_tracked'):
            encoder[key.removeprefix('encoder.')] = value
    # Fold the training adapters into the projections they modify. The
    # imported model stores one weight and bias per affine operation.
    for key in tuple(encoder):
        if key.endswith('.down.weight'):
            root = key.removesuffix('.down.weight')
            base = encoder.pop(f'{root}.base.weight', None)
            if base is None:
                base = encoder[f'{root}.weight']
            encoder[f'{root}.weight'] = base + encoder.pop(f'{root}.up.weight') @ encoder.pop(key)
            if f'{root}.base.bias' in encoder:
                encoder[f'{root}.bias'] = encoder.pop(f'{root}.base.bias')
    bias = state['ipa_head.bias'].clone()
    # Preserve calibration specified by the checkpoint's inference recipe
    # as part of the trainable readout.
    bias[0] += blank_bias_offset
    checkpoint = dict(schema=CHECKPOINT_SCHEMA, stem_sha256=sha256(stem),
                      float16_boundaries=tuple(float16_boundaries),
                      ipa_version=IPA_VERSION, symbols=phone_symbols(),
                      encoder=encoder, head={'ipa_head.weight': state['ipa_head.weight'],
                                             'ipa_head.bias': bias})
    _save(output, lambda file: torch.save(checkpoint, file))
    return dict(checkpoint=str(output), sha256=sha256(output))


def load_appearance_observations(path, stem_sha256):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(data['metadata'].item())
        if metadata.get('stem') != stem_sha256:
            raise ValueError('Mouth appearance was captured with a different stem')
        clock, source = timeline(data['timestamps'], data['start'].item(), data['end'].item(), .05)
        raw, valid = data['appearance'], data['appearance_valid']
        if raw.shape != (len(data['timestamps']), 512) or valid.shape != (len(raw),):
            raise ValueError('Expected 512 appearance features and an availability flag per video frame')
        source = source[:-1]
        present = source >= 0
        visible = np.zeros(len(source), dtype=bool)
        visible[present] = valid[source[present]]
        features = np.zeros((len(source), 512), dtype=np.float32)
        features[visible] = raw[source[visible]]
    if not visible.any() or not np.isfinite(features).all():
        raise ValueError('Video has no usable mouth appearance')
    return features, visible, clock[:-1], metadata


class VisualCTC:
    def __init__(self, checkpoint):
        self._initialize(_load(checkpoint))

    @classmethod
    def from_parameters(cls, source):
        model = cls.__new__(cls)
        model._initialize(source)
        return model

    def _initialize(self, source):
        if source.get('schema') != CHECKPOINT_SCHEMA:
            raise ValueError('Unsupported visual IPA CTC checkpoint')
        self.stem_sha256 = source['stem_sha256']
        self.symbols = source['symbols']
        self.float16_boundaries = source.get('float16_boundaries', ())
        weights = _tensors(source['encoder'])
        self.encoder = {key: value for key, value in weights.items() if not key.startswith('encoders.')}
        self.layers = []
        for index in range(12):
            prefix = f'encoders.{index}.'
            self.layers.append({key.removeprefix(prefix): value for key, value in weights.items()
                                if key.startswith(prefix)})
        self.head = _tensors(source['head'])
        if (any(not layer for layer in self.layers)
                or self.head['ipa_head.weight'].shape != (len(self.symbols), 768)
                or self.head['ipa_head.bias'].shape != (len(self.symbols),)):
            raise ValueError('Inconsistent visual IPA CTC checkpoint')

    def observations(self, path):
        return load_appearance_observations(path, self.stem_sha256)[:3]

    def encode(self, features, visible, block_size):
        return encode_appearance(features, visible, self.encoder, self.layers, block_size,
                                 self.float16_boundaries)


def _known_ipa(row, lookup):
    ipa = row.get('ipa')
    if ipa is None and 'text' in row:
        from .mandarin import text_tokens
        ipa = text_tokens(row['text'], 'ipa')
    if not isinstance(ipa, list) or not ipa:
        raise ValueError(f'{row["id"]}: expected a known reading with IPA')
    try:
        return [lookup[unit] for unit in ipa]
    except (KeyError, TypeError) as error:
        raise ValueError(f'{row["id"]}: IPA outside the source inventory') from error


def adapt(manifest, checkpoint, output, steps=160, rate=.0007, seed=363, block_size=128):
    started = monotonic()
    if Path(output).resolve() == Path(checkpoint).resolve():
        raise ValueError('Personal IPA weights need a separate output file')
    model = VisualCTC(checkpoint)
    source_digest = sha256(checkpoint)
    rows = sorted(read_jsonl(manifest), key=lambda row: row['id'])
    speakers = {row.get('speaker') for row in rows}
    if (len(speakers) != 1 or not next(iter(speakers)) or steps < 1
            or not isfinite(rate) or rate <= 0 or block_size < 1):
        raise ValueError('Expected one speaker with known readings and positive fit parameters')
    lookup = {phone: index for index, phone in enumerate(model.symbols) if index != 0}
    known = []
    for row in rows:
        if row.get('status') == 'failed':
            raise ValueError(f'{row["id"]}: cannot use a failed calibration capture')
        target = _known_ipa(row, lookup)
        features, visible, _ = model.observations(row['observations'])
        repeats = sum(left == right for left, right in zip(target, target[1:]))
        if len(target) + repeats > len(features):
            raise ValueError(f'{row["id"]}: known IPA cannot align to the calibration video')
        known.append((torch.from_numpy(model.encode(features, visible, block_size)), target))

    fitted = {name: torch.tensor(values, requires_grad=True) for name, values in model.head.items()}
    optimizer = torch.optim.AdamW(fitted.values(), lr=rate, weight_decay=.01)
    rng = Random(seed)
    schedule = []
    for _ in range(steps):
        if not schedule:
            schedule = list(range(len(known)))
            rng.shuffle(schedule)
        features, targets = known[schedule.pop()]
        optimizer.zero_grad()
        logits = F.linear(features, fitted['ipa_head.weight'], fitted['ipa_head.bias'])
        scores = ctc_sequence_logprobs(logits.double().log_softmax(dim=-1), [targets])
        loss = -scores[0] / len(targets)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite CTC loss on the known readings')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(fitted.values(), 2.)
        optimizer.step()
    personal = dict(schema=PERSONAL_SCHEMA, source_sha256=source_digest,
                    speaker=next(iter(speakers)), readings=[row['id'] for row in rows],
                    head={name: value.detach() for name, value in fitted.items()})
    _save(output, lambda file: torch.save(personal, file))
    return dict(recordings=len(known), steps=steps, seconds=monotonic()-started, personal=str(output))


def predict(manifest, checkpoint, output, personal=None, beam=64, top=8, block_size=128):
    model = VisualCTC(checkpoint)
    head, speaker, known = model.head, None, set()
    if personal is not None:
        state = _load(personal)
        if state.get('schema') != PERSONAL_SCHEMA or state['source_sha256'] != sha256(checkpoint):
            raise ValueError('Personal IPA weights belong to a different source model')
        head, speaker, known = _tensors(state['head']), state['speaker'], set(state['readings'])
    rows = read_jsonl(manifest)
    if (not rows or min(beam, top, block_size) < 1
            or any({'ipa', 'ipa_variants', 'text', 'audio'} & row.keys() for row in rows)):
        raise ValueError('Expected video-only queries and positive inference parameters')
    if known & {row['id'] for row in rows}:
        raise ValueError('Query recordings overlap the known readings used for adaptation')
    output = Path(output)
    predictions = []
    for row in rows:
        identifier = row['id']
        if row.get('status') == 'failed':
            predictions.append(dict(id=identifier, status='failed', error=row.get('error', 'Capture failed')))
            continue
        try:
            if speaker is not None and row.get('speaker') != speaker:
                raise ValueError('Query speaker does not match the personal checkpoint')
            features, visible, clock = model.observations(row['observations'])
            hidden = model.encode(features, visible, block_size)
            logp = log_softmax(linear(hidden, head, 'ipa_head'))
            validate_ipa_distribution(logp, model.symbols, clock, identifier)
            candidates = prefix_beam_search(logp, width=beam, top_n=top)
            log_mass = np.logaddexp.reduce([item.log_probability for item in candidates])
            identity = hash_bytes(identifier.encode())
            identity.update(logp.tobytes())
            identity.update(clock.tobytes())
            identity.update(visible.tobytes())
            identity.update(json.dumps(model.symbols).encode())
            filename = identity.hexdigest()
            posterior = output / 'posteriors' / f'{filename}.npz'
            _save(posterior, lambda file: np.savez_compressed(
                file, log_probs=logp, timestamps=clock, symbols=model.symbols, appearance_valid=visible))
            predictions.append(dict(id=identifier, status='ok', posterior=str(posterior.resolve()),
                omitted_probability=max(0., -expm1(log_mass)), candidates=[
                    dict(ipa=[model.symbols[index] for index in item.tokens],
                         log_probability=item.log_probability) for item in candidates]))
        except (KeyError, OSError, ValueError) as error:
            predictions.append(dict(id=identifier, status='failed', error=str(error)))
    write_jsonl(output / 'predictions.jsonl', predictions)
    return dict(recordings=len(rows), failed=sum(row['status'] != 'ok' for row in predictions))
