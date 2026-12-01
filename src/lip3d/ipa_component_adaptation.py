"""Fit the upper visual layers and IPA readout on one speaker's known readings."""

from __future__ import annotations

import math
from pathlib import Path
from random import Random
from time import monotonic

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .common import read_jsonl
from .ipa_component_decoder import grouped_logits
from .ipa_component_workflow import ComponentModel, PERSONAL
from .ipa_syllable_workflow import known_syllables
from .visual_ctc_encoder import encode_appearance, relative_positions
from .visual_ctc_workflow import _save


class PersonalVisualEncoder:
    """Differentiable continuation from the six frozen ViSpeR blocks."""

    def __init__(self, parameters):
        self.p = parameters

    def linear(self, x, prefix):
        value = F.linear(x, self.p[prefix + '.weight'], self.p.get(prefix + '.bias'))
        if prefix + '.down.weight' in self.p:
            value = value + F.linear(F.linear(x, self.p[prefix + '.down.weight']),
                                     self.p[prefix + '.up.weight'])
        return value

    def norm(self, x, prefix):
        return F.layer_norm(x, (x.shape[-1],), self.p[prefix + '.weight'], self.p[prefix + '.bias'], 1.e-12)

    def ff(self, x, prefix):
        return self.linear(F.relu(self.linear(x, prefix + '.w_1')), prefix + '.w_2')

    def attention(self, x, prefix, positions, visible):
        heads, depth = self.p[prefix + '.pos_bias_u'].shape
        def project(value, name):
            return self.linear(value, prefix + '.linear_' + name).reshape(-1, heads, depth).transpose(0, 1)
        query, key, value = [project(x, name) for name in ('q', 'k', 'v')]
        pos = project(positions, 'pos')
        q_content = query + self.p[prefix + '.pos_bias_u'][:, None]
        q_position = query + self.p[prefix + '.pos_bias_v'][:, None]
        indices = torch.arange(len(x), device=x.device)
        offsets = len(x) - 1 + indices[None, :] - indices[:, None]
        relative = (q_position @ pos.transpose(1, 2)).gather(2, offsets.expand(heads, -1, -1))
        scores = ((q_content @ key.transpose(1, 2)) + relative) / math.sqrt(depth)
        attended = scores.masked_fill(~visible, -torch.inf).softmax(-1) @ value
        return self.linear(attended.transpose(0, 1).flatten(1), prefix + '.linear_out')

    def convolution(self, x, prefix, visible):
        def conv(value, name, *, groups=1, padding=0):
            return F.conv1d(value, self.p[prefix + name + '.weight'], self.p[prefix + name + '.bias'],
                            groups=groups, padding=padding)
        x = F.glu(conv(x.T[None], '.pointwise_cov1'), dim=1)
        x = x.masked_fill(~visible, 0.)
        kernel = self.p[prefix + '.depthwise_conv.weight']
        x = conv(x, '.depthwise_conv', groups=kernel.shape[0], padding=kernel.shape[-1] // 2)
        x = F.batch_norm(x, self.p[prefix + '.norm.running_mean'], self.p[prefix + '.norm.running_var'],
                         self.p[prefix + '.norm.weight'], self.p[prefix + '.norm.bias'], training=False)
        return conv(F.silu(x), '.pointwise_cov2')[0].T

    def layer(self, x, key, positions, visible):
        x = x + .5 * self.ff(self.norm(x, key + 'norm_ff_macaron'), key + 'feed_forward_macaron')
        x = x + self.attention(self.norm(x, key + 'norm_mha'), key + 'self_attn', positions, visible)
        x = x + self.convolution(self.norm(x, key + 'norm_conv'), key + 'conv_module', visible)
        x = x + .5 * self.ff(self.norm(x, key + 'norm_ff'), key + 'feed_forward')
        return self.norm(x, key + 'norm_final')

    def __call__(self, x, visible):
        positions = torch.as_tensor(relative_positions(len(x), x.shape[1]), device=x.device)
        for layer in range(6, 12):
            key = f'encoders.{layer}.'
            # Recompute each deterministic block during backpropagation. Only
            # one block's attention matrices need to be resident at a time.
            x = checkpoint(self.layer, x, key, positions, visible, use_reentrant=False, preserve_rng_state=False)
        return self.norm(x, 'after_norm')


def _reading(model, row):
    groups = known_syllables(row, model.inventory)
    decoder = model.decoder
    embeddings = decoder._parameters['component_embedding']
    initial = decoder._parameters['initial_embedding']
    labels = [decoder.rows[g] for g in groups]
    # Known orthography can distinguish components of the same IPA syllable.
    # Explicit IPA alone uses the mean embedding until a video posterior is available.
    units = [embeddings[ids].mean(0) for ids in labels]
    anchors = [-1] * len(groups)
    opening = False
    if 'text' in row:
        from .mandarin import normalize_text
        glyphs = normalize_text(row['text'])
        if len(glyphs) != len(groups):
            raise ValueError('The known text and IPA must have equal syllable counts')
        for i, (glyph, group) in enumerate(zip(glyphs, groups, strict=True)):
            forms = model.source['calibration_glyphs'].get(glyph, {})
            index = forms.get('prefixed', forms.get('plain'))
            if i == 0:
                opening = 'plain' in forms and 'prefixed' not in forms
            if index is not None and decoder.components[index].item() == group:
                anchors[i] = index
                units[i] = embeddings[index]
    prefix = [initial[0], initial[1]] + ([initial[2]] if opening else [])
    targets = [-1] + ([decoder.opening] if opening else []) + groups + [decoder.eos]
    anchors = [-1] + ([len(embeddings) + 1] if opening else []) + anchors + [len(embeddings)]
    return (torch.stack(prefix + units), torch.tensor(targets), torch.tensor(anchors), torch.tensor(groups))


def _loss(model, visual_encoder, sample):
    prefix, visible, embedding, targets, anchors, groups = sample
    hidden = visual_encoder(prefix, visible)
    decoder = model.decoder
    video = decoder.prepare_video(hidden, visible)
    causal = torch.ones((len(targets), len(targets)), dtype=torch.bool).tril()

    def logits(embedding):
        values = decoder.positioned(embedding[None], 0)
        for layer, source in zip(decoder._layers, video.key_values, strict=True):
            values, _ = decoder._layer(values, layer, source, video.visible, causal)
        return decoder.component_logits(values)[0]

    with torch.no_grad():
        first = logits(embedding)
        valid = targets[:-1] >= 0
        matching = decoder.read_groups[None] == targets[:-1, None]
        posterior = first[:-1].masked_fill(~matching, -1.e9).softmax(-1)
        component_embeddings = torch.cat((decoder._parameters['component_embedding'],
                                          decoder._parameters['initial_embedding'][[0, 2]]))
        conditioned = embedding.clone()
        conditioned[1:] = torch.where(valid[:, None], posterior @ component_embeddings, embedding[1:])
    second = logits(conditioned)
    syllable_logits = grouped_logits(second, decoder.read_groups, decoder.groups + 2)
    ar = F.cross_entropy(syllable_logits, targets, ignore_index=-1)
    auxiliary = F.cross_entropy(second, anchors, ignore_index=-1)
    frame = grouped_logits(decoder._linear(hidden, 'frame_layer'), decoder.frame_groups, decoder.groups + 1)
    ctc = F.ctc_loss(frame.log_softmax(-1)[:, None], groups + 1, [len(hidden)], [len(groups)])
    return ar + .25 * ctc + .22 * auxiliary


def adapt(manifest, backbone, model, output, steps=80, rate=.0001, seed=271, block_size=128):
    started = monotonic()
    if (min(steps, block_size) < 1 or not math.isfinite(rate) or rate <= 0.
            or Path(output).resolve() in {Path(p).resolve() for p in (manifest, backbone, model)}):
        raise ValueError('Expected positive training parameters and a separate output')
    recognizer = ComponentModel(backbone, model, training=True)
    rows = read_jsonl(manifest)
    speakers, ids = {r.get('speaker') for r in rows}, [r['id'] for r in rows]
    if (recognizer.speaker is not None or len(speakers) != 1 or not next(iter(speakers))
            or len(set(ids)) != len(ids) or set(ids).intersection(recognizer.source['training_ids'])):
        raise ValueError('Provide separate known readings for one new speaker and a source model')
    samples = []
    for row in rows:
        f, visible, _ = recognizer.visual.observations(row['observations'])
        x = encode_appearance(f, visible, recognizer.visual.encoder, recognizer.visual.layers[:6],
                              block_size, (6,), final_norm=False)
        samples.append((torch.from_numpy(x), torch.from_numpy(visible), *_reading(recognizer, row)))
    # Cache only the frozen prefix per reading. Accumulate two gradients serially
    # so peak activation memory depends on the longest single recording.
    del recognizer.visual
    enc = recognizer.encoder_parameters
    dec = recognizer.decoder_parameters
    conv = {k.removeprefix('encoder.') for k in recognizer.source['convolutions']}
    low_rank = lambda k: k.endswith(('.down.weight', '.up.weight'))
    enc_keys = [k for k in enc if k in conv or low_rank(k)]
    dec_keys = [k for k in dec if low_rank(k)]
    for weights, keys in ((enc, enc_keys), (dec, dec_keys)):
        for key in keys:
            weights[key] = weights[key].detach().clone().requires_grad_()
    encoder = PersonalVisualEncoder(enc)
    shared = [enc[k] for k in enc_keys if k not in conv] + [dec[k] for k in dec_keys]
    motion = [enc[k] for k in enc_keys if k in conv]
    optimizer = torch.optim.AdamW([dict(params=shared), dict(params=motion, lr=rate * .2)], lr=rate)
    rng = Random(seed)
    order = list(range(len(samples)))
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        for offset in range(2):
            index = (2 * step + offset) % len(samples)
            if index == 0:
                rng.shuffle(order)
            loss = _loss(recognizer, encoder, samples[order[index]])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite personal calibration loss')
            (loss * .5).backward()
        torch.nn.utils.clip_grad_norm_(shared + motion, 2.)
        optimizer.step()
    result = dict(schema=PERSONAL, source=recognizer.identity['model'], speaker=next(iter(speakers)),
                  known=ids, encoder={k: enc[k].detach() for k in enc_keys},
                  decoder={k: dec[k].detach() for k in dec_keys})
    _save(output, lambda f: torch.save(result, f))
    return dict(speaker=result['speaker'], recordings=len(rows), steps=steps, seconds=monotonic() - started)
