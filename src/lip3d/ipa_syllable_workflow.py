"""Calibrate, predict and score whole-video IPA with a learned syllable decoder."""

from __future__ import annotations

from hashlib import sha256 as hash_bytes
from itertools import islice
import json
from math import expm1, isfinite
from pathlib import Path
from random import Random
from time import monotonic

import numpy as np
import torch

from .common import read_jsonl, sha256, write_jsonl
from .ctc import emission_count_probabilities, log_softmax
from .ipa_syllable_decoder import IPASyllableDecoder
from .ipa_syllable_search import SyllableInventory, conditional_logits, search, sequence_log_probability
from .visual_ctc_encoder import linear
from .visual_ctc_workflow import VisualCTC, _load, _save


DECODER_SCHEMA = 'lip3d.ipa-syllable-decoder.v1'
PERSONAL_SCHEMA = 'lip3d.ipa-syllable-personal.v1'
EVIDENCE_SCHEMA = 'lip3d.ipa-syllable-posterior.v1'


class Recognizer:
    def __init__(self, visual_checkpoint, decoder_checkpoint, personal=None):
        self.identity = dict(schema=EVIDENCE_SCHEMA, visual=sha256(visual_checkpoint),
                             decoder=sha256(decoder_checkpoint))
        self.visual = VisualCTC(visual_checkpoint)
        source = _load(decoder_checkpoint)
        if (source.get('schema') != DECODER_SCHEMA
                or self.identity['visual'] != source.get('visual_sha256')):
            raise ValueError('The IPA syllable decoder requires its original visual checkpoint')
        self.inventory = SyllableInventory(source['syllables'])
        if any(phone not in self.visual.symbols[1:] for group in self.inventory.groups for phone in group):
            raise ValueError('The IPA syllable and CTC alphabets differ')
        self.parameters = dict(source['parameters'])
        self.heads = source['heads']
        self.speaker = None
        self.known = set()
        self.personal = tuple(
            name for name in self.parameters if '.src_attn.' in name
            and name.endswith(('.down.weight', '.up.weight')))
        if personal is not None:
            fitted = _load(personal)
            if (fitted.get('schema') != PERSONAL_SCHEMA or fitted['source'] != self.identity
                    or set(fitted['parameters']) != set(self.personal)):
                raise ValueError('The personal IPA parameters require their original source model')
            self.parameters.update(fitted['parameters'])
            self.speaker = fitted['speaker']
            self.known = set(fitted['known'])
            self.identity['personal'] = sha256(personal)
        self.decoder = IPASyllableDecoder(self.parameters, self.heads)
        if self.decoder.groups != len(self.inventory.groups) or self.decoder.width != 768:
            raise ValueError('The IPA syllable decoder has incompatible visual or output dimensions')

    def encode(self, row, block_size):
        features, visible, clock = self.visual.observations(row['observations'])
        return self.visual.encode(features, visible, block_size), visible, clock

    def posterior(self, row, block_size):
        hidden, visible, clock = self.encode(row, block_size)
        counts = emission_count_probabilities(log_softmax(linear(hidden, self.visual.head, 'ipa_head')))
        return hidden, visible, clock, counts


def known_syllables(row, inventory):
    groups = row.get('syllables')
    if groups is None and 'text' in row:
        from .mandarin import pronunciation
        from .phone_units import syllable_phones

        groups = [syllable_phones(part['pinyin']) for part in pronunciation(row['text'])]
    if groups is None and isinstance(row.get('ipa'), list):
        possibilities = list(islice(inventory.segmentations(row['ipa']), 2))
        if len(possibilities) == 1 and possibilities[0]:
            return list(possibilities[0])
    try:
        selected = [inventory.ids[tuple(group)] for group in groups]
    except (KeyError, TypeError) as error:
        raise ValueError(f'{row["id"]}: expected a known text or explicit supported IPA syllables') from error
    if not selected or ('ipa' in row and list(inventory.render(selected)) != row['ipa']):
        raise ValueError(f'{row["id"]}: syllables must match the known IPA reading')
    return selected


def adapt(manifest, visual, decoder, output, steps=80, rate=.0003, seed=659, block_size=128):
    started = monotonic()
    if (min(steps, block_size) < 1 or not isfinite(rate) or rate <= 0.
            or Path(output).resolve() in [Path(p).resolve() for p in (visual, decoder)]):
        raise ValueError('Expected positive fit parameters and a separate personal output file')
    recognizer = Recognizer(visual, decoder)
    rows = sorted(read_jsonl(manifest), key=lambda row: row['id'])
    speakers = {row.get('speaker') for row in rows}
    if len(speakers) != 1 or not next(iter(speakers)) or not recognizer.personal:
        raise ValueError('Expected known readings for one speaker and a calibratable IPA decoder')
    inventory = recognizer.inventory
    lengths = torch.as_tensor(inventory.lengths)
    training = []
    for row in rows:
        if row.get('status') == 'failed':
            raise ValueError(f'{row["id"]}: cannot use a failed calibration capture')
        units = torch.tensor(known_syllables(row, inventory))
        hidden, visible, _ = recognizer.encode(row, block_size)
        remaining = lengths[units].flip((0,)).cumsum(0).flip((0,))
        if remaining[0] > len(hidden):
            raise ValueError(f'{row["id"]}: known IPA exceeds the visual count support')
        history = torch.cat((units.new_tensor([inventory.bos]), units[:-1]))
        training.append((torch.from_numpy(hidden), torch.from_numpy(visible), units, history, remaining))

    parameters = {name: recognizer.parameters[name].detach().clone().requires_grad_()
                  for name in recognizer.personal}
    model = IPASyllableDecoder(recognizer.parameters | parameters, recognizer.heads)
    optimizer = torch.optim.AdamW(parameters.values(), lr=rate)
    sampler = Random(seed)
    for _ in range(steps):
        batch = sampler.sample(training, min(2, len(training)))
        total = sum(len(item[2]) for item in batch)
        optimizer.zero_grad(set_to_none=True)
        for hidden, visible, units, history, remaining in batch:
            logits = model.forward(history[None], hidden[None], visible[None])[0]
            logp = conditional_logits(logits, remaining, inventory)
            loss = -logp.gather(-1, units[:, None]).sum() / total
            loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters.values(), 2., error_if_nonfinite=True)
        optimizer.step()
    fitted = dict(schema=PERSONAL_SCHEMA, source=recognizer.identity, speaker=next(iter(speakers)),
                  known=[row['id'] for row in rows], parameters={name: p.detach() for name, p in parameters.items()})
    _save(output, lambda file: torch.save(fitted, file))
    return dict(recordings=len(rows), steps=steps, seconds=monotonic() - started, personal=str(output))


def predict(manifest, visual, decoder, output, personal=None, beam=8, top=8, block_size=128,
            segmentation_batch=4):
    if min(beam, top, block_size, segmentation_batch) < 1:
        raise ValueError('Expected positive IPA search and batch sizes')
    recognizer = Recognizer(visual, decoder, personal)
    rows = read_jsonl(manifest)
    if (not rows or any({'ipa', 'ipa_variants', 'text', 'audio', 'syllables'} & row.keys() for row in rows)
            or recognizer.known & {row['id'] for row in rows}):
        raise ValueError('Expected pure-video queries separate from the known readings')
    output = Path(output)
    predictions = []
    metadata = json.dumps(recognizer.identity, sort_keys=True)
    for row in rows:
        identifier = row['id']
        if row.get('status') == 'failed':
            predictions.append(dict(id=identifier, status='failed', error=row.get('error', 'Capture failed')))
            continue
        try:
            if recognizer.speaker is not None and recognizer.speaker != row.get('speaker'):
                raise ValueError('Query speaker does not match the personal checkpoint')
            hidden, visible, clock, counts = recognizer.posterior(row, block_size)
            visual_states, available = torch.from_numpy(hidden), torch.from_numpy(visible)
            inventory, model = recognizer.inventory, recognizer.decoder
            proposed = search(model, visual_states, available, inventory, counts, beam, top)
            sequences = sorted({inventory.render(path) for _, path in proposed})
            candidates = [dict(ipa=list(ipa), log_probability=sequence_log_probability(
                model, visual_states, available, inventory, counts, ipa, segmentation_batch)) for ipa in sequences]
            candidates.sort(key=lambda item: -item['log_probability'])
            log_mass = np.logaddexp.reduce([item['log_probability'] for item in candidates])
            mass_id = hash_bytes(metadata.encode())
            mass_id.update(identifier.encode())
            for array in (hidden, visible, clock, counts):
                mass_id.update(array.tobytes())
            posterior = output / 'posteriors' / f'{mass_id.hexdigest()}.npz'
            _save(posterior, lambda file: np.savez_compressed(
                file, hidden=hidden, visible=visible, timestamps=clock, counts=counts, metadata=metadata))
            predictions.append(dict(id=identifier, status='ok', posterior=str(posterior.resolve()),
                                    omitted_probability=max(0., -expm1(log_mass)), candidates=candidates))
        except (KeyError, OSError, ValueError) as error:
            predictions.append(dict(id=identifier, status='failed', error=str(error)))
    write_jsonl(output / 'predictions.jsonl', predictions)
    return dict(recordings=len(rows), failed=sum(row['status'] != 'ok' for row in predictions))


def score(posterior, visual, decoder, units, personal=None, segmentation_batch=4):
    recognizer = Recognizer(visual, decoder, personal)
    with np.load(posterior, allow_pickle=False) as recorded:
        if json.loads(recorded['metadata'].item()) != recognizer.identity:
            raise ValueError('Posterior and IPA syllable checkpoints differ')
        hidden, visible, counts = [recorded[name] for name in ('hidden', 'visible', 'counts')]
    if (hidden.ndim != 2 or hidden.shape[1] != recognizer.decoder.width
            or visible.shape != (len(hidden),) or visible.dtype != bool
            or not visible.any() or not np.isfinite(hidden).all()
            or counts.shape != (len(hidden) + 1,) or not np.isfinite(counts).all()
            or (counts < 0.).any() or not np.isclose(counts.sum(), 1.)):
        raise ValueError('Invalid IPA syllable posterior')
    value = sequence_log_probability(recognizer.decoder, torch.from_numpy(hidden),
                                     torch.from_numpy(visible), recognizer.inventory, counts,
                                     units, segmentation_batch)
    return dict(ipa=units, log_probability=value if isfinite(value) else None)
