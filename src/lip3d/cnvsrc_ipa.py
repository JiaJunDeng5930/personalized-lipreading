"""Encode a smoothed mouth view and personalize the independent CNVSRC IPA decoder."""
from __future__ import annotations

from hashlib import sha256 as hash_bytes
import json
from math import sqrt
from pathlib import Path
from random import Random
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from .cnvsrc_ipa_weights import PackedWeights, SCHEMA
from .common import read_jsonl, sha256, write_jsonl
from .ipa_component_decoder import IPAComponentDecoder, PrefixState, PronunciationDistribution, grouped_logits
from .ipa_component_workflow import fold
from .ipa_syllable_search import SyllableInventory
from .ipa_syllable_workflow import known_syllables
from .syllable_ctc_prefix import SyllableCTCPrefix
from .visual_ctc_encoder import encode_appearance
from .visual_ctc_workflow import _load, _save, load_appearance_observations


PERSONAL = 'lip3d.cnvsrc-ipa-personal.v1'


class _EncoderLayers:
    def __init__(self, packed):
        self.packed = packed

    def __len__(self):
        return 12

    def __iter__(self):
        for index in range(len(self)):
            yield self.packed.take(f'encoder.encoders.{index}.')


def _checkpoint(path):
    state = _load(path)
    if state.get('schema') != SCHEMA:
        raise ValueError('Expected an imported CNVSRC IPA readout')
    return state


def _identity(row, digest, forward):
    if not isinstance(digest, str) or len(digest) != 64 or row.get('video_sha256', digest) != digest:
        raise ValueError('CNVSRC observations require the same raw video as the manifest')
    return dict(id=row['id'], speaker=row['speaker'], video_sha256=digest, forward=forward)


@torch.inference_mode()
def encode(manifest, model, output, block_size=128):
    if block_size < 1:
        raise ValueError('Expected a positive attention block size')
    state = _checkpoint(model)
    stem, forward = state['stem'], state['forward']
    del state
    weights = Path(model).parent / 'forward.npz'
    if sha256(weights) != forward:
        raise ValueError('The CNVSRC encoder differs from the imported checkpoint')
    rows = read_jsonl(manifest)
    with np.load(weights, allow_pickle=False) as source:
        packed = PackedWeights(source)
        constant = {p + k: v for p in ('embed.0.', 'after_norm.') for k, v in packed.take('encoder.' + p).items()}
        for row in rows:
            if row.get('status') == 'failed':
                continue
            try:
                features, visible, times, metadata = load_appearance_observations(row['observations'], stem)
                info = _identity(row, metadata.get('video_sha256'), forward)
                identity = json.dumps(info, sort_keys=True)
                path = Path(output) / 'encoded' / (hash_bytes(identity.encode()).hexdigest() + '.npz')
                if not path.is_file():
                    h = encode_appearance(features, visible, constant, _EncoderLayers(packed), block_size, (6, 13))
                    _save(path, lambda f: np.savez_compressed(f, hidden=h.astype('f2'), visible=visible,
                                                             timestamps=times, metadata=identity))
                row.update(status='ok', cnvsrc_evidence=str(path.resolve()), video_sha256=info['video_sha256'])
            except (ValueError, KeyError, OSError) as error:
                row.update(status='failed', error=str(error))
    write_jsonl(Path(output) / 'manifest.jsonl', rows)
    return dict(recordings=len(rows), failed=sum(r.get('status') == 'failed' for r in rows))


class _MandarinDecoder(IPAComponentDecoder):
    def start(self, video, log_frames):
        hidden, cache = self.step_embedding(self._parameters['initial_embedding'][:1], 0, video)
        return PrefixState(hidden, cache, SyllableCTCPrefix(log_frames), 1)


class CNVSRCReadout:
    def __init__(self, model, personal=None, *, training=False):
        state = _checkpoint(model)
        self.forward = state['forward']
        self.identity = dict(model=sha256(model))
        self.speaker, self.known = None, set()
        self.inventory = SyllableInventory(state['groups'])
        self.glyphs = state['calibration_glyphs']
        p = state['parameters']
        self.updates = {}
        if training:
            random = torch.Generator().manual_seed(65)
            projections = [k.removesuffix('.weight') for k in sorted(p)
                           if k.endswith(('.src_attn.linear_q.weight', '.src_attn.linear_v.weight'))]
            for key in projections + ['frame_layer', 'output_layer']:
                outputs, inputs = p[key + '.weight'].shape
                self.updates[key + '.down.weight'] = torch.randn(16, inputs, generator=random) / sqrt(inputs)
                self.updates[key + '.up.weight'] = torch.zeros(outputs, 16)
        groups = state['groups_for_rows']
        self.channel = torch.zeros(p['component_embedding'].shape[1])
        self.offset = torch.zeros_like(self.channel)
        if personal is not None:
            ck = _load(personal)
            if ck.get('schema') != PERSONAL or ck.get('model') != self.identity['model']:
                raise ValueError('The personal IPA readout belongs to another CNVSRC model')
            self.updates = ck['updates']
            self.channel, self.offset = ck['channel'], ck['offset']
            self.known, self.speaker = set(ck['known']), ck['speaker']
            self.identity['personal'] = sha256(personal)
        if training:
            for value in self.trainable():
                value.requires_grad_()
        p.update(self.updates)
        frame_groups = torch.cat((groups + 1, groups.new_zeros(2)))
        self.decoder = _MandarinDecoder(p if training else fold(p), groups, frame_groups)

    def trainable(self):
        return [*self.updates.values(), self.channel, self.offset]

    def observe(self, row):
        with np.load(row['cnvsrc_evidence'], allow_pickle=False) as evidence:
            metadata = json.loads(evidence['metadata'].item())
            if metadata != _identity(row, row['video_sha256'], self.forward):
                raise ValueError('The CNVSRC evidence and input recording differ')
            h, visible, times = evidence['hidden'].astype(np.float32), evidence['visible'], evidence['timestamps']
        if (h.shape != (len(times), self.decoder.width) or visible.dtype != bool or visible.shape != times.shape
                or times.ndim != 1 or not np.isfinite(times).all() or (np.diff(times) <= 0).any()
                or not visible.any() or not np.isfinite(h).all()):
            raise ValueError('Invalid CNVSRC video evidence')
        return h, visible, times

    def normalized_hidden(self, raw):
        return torch.from_numpy(raw) * (1. + self.channel) + self.offset

    def distribution(self, raw, visible):
        return PronunciationDistribution(self.decoder, self.inventory, self.normalized_hidden(raw),
                                         torch.from_numpy(visible), .30)

    def reading(self, row):
        groups = known_syllables(row, self.inventory)
        anchors = [-1] * len(groups)
        if 'text' in row:
            from .mandarin import normalize_text
            glyphs = normalize_text(row['text'])
            if len(glyphs) != len(groups):
                raise ValueError('The known text and IPA have different syllable counts')
            anchors = [self.glyphs.get(c, -1) for c in glyphs]
        return groups, anchors

    def loss(self, sample):
        raw, visible, groups, anchors = sample
        hidden = self.normalized_hidden(raw)
        decoder = self.decoder
        video = decoder.prepare_video(hidden, torch.from_numpy(visible))
        embeddings = decoder._parameters['component_embedding']
        start = decoder._parameters['initial_embedding'][0]
        initial = torch.stack([start] + [embeddings[i] if i >= 0 else embeddings[decoder.rows[g]].mean(0)
                                         for i, g in zip(anchors, groups, strict=True)])
        causal = torch.ones((len(initial), len(initial)), dtype=torch.bool).tril()

        def scores(sequence):
            h = decoder.positioned(sequence[None], 0)
            for layer, source in zip(decoder._layers, video.key_values, strict=True):
                h, _ = decoder._layer(h, layer, source, video.visible, causal)
            return decoder.component_logits(h)[0]

        syllables = torch.tensor(groups)
        with torch.no_grad():
            first = scores(initial)
            mask = syllables[:, None] == decoder.components
            posterior = first[:-1, :len(embeddings)].masked_fill(~mask, -1.e9).softmax(-1)
            conditioned = torch.cat((initial[:1], posterior @ embeddings))
        logits = scores(conditioned)
        ar = F.cross_entropy(grouped_logits(logits, decoder.read_groups, decoder.groups + 2),
                             torch.tensor(groups + [decoder.eos]))
        anchor = F.cross_entropy(logits, torch.tensor(anchors + [len(embeddings)]), ignore_index=-1)
        frame = grouped_logits(decoder._linear(hidden, 'frame_layer'), decoder.frame_groups, decoder.groups + 1)
        ctc = F.ctc_loss(frame.log_softmax(-1)[:, None], syllables + 1, [len(hidden)], [len(groups)])
        return ar + .3 * ctc + .25 * anchor


def adapt(manifest, model, output, steps=80):
    if steps < 1 or Path(output).resolve() in {Path(p).resolve() for p in (manifest, model)}:
        raise ValueError('Expected positive training steps and a separate personal checkpoint')
    started = monotonic()
    reader = CNVSRCReadout(model, training=True)
    rows = read_jsonl(manifest)
    speakers = {r['speaker'] for r in rows}
    if len(speakers) != 1:
        raise ValueError('Personal calibration requires readings from one speaker')
    samples = [(*reader.observe(r)[:2], *reader.reading(r)) for r in rows if r.get('status') != 'failed']
    if not samples:
        raise ValueError('No available known readings for CNVSRC calibration')
    optimizer = torch.optim.AdamW(reader.trainable(), lr=.0006)
    random = Random(271)
    order = list(range(len(samples)))
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        for offset in range(2):
            index = (2 * step + offset) % len(order)
            if index == 0:
                random.shuffle(order)
            loss = reader.loss(samples[order[index]])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite CNVSRC calibration loss')
            (loss * .5).backward()
        torch.nn.utils.clip_grad_norm_(reader.trainable(), 2.)
        optimizer.step()
    state = dict(schema=PERSONAL, model=reader.identity['model'], speaker=next(iter(speakers)),
                 known=[r['id'] for r in rows], updates={k: v.detach() for k, v in reader.updates.items()},
                 channel=reader.channel.detach(), offset=reader.offset.detach())
    _save(output, lambda f: torch.save(state, f))
    return dict(speaker=state['speaker'], recordings=len(samples), failed=len(rows)-len(samples),
                steps=steps, seconds=monotonic() - started)
