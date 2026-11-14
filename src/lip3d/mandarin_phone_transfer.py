"""A lossy Mandarin pronunciation bridge into an already learned English head."""
from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path

import torch

from .common import read_jsonl, save_json, sha256, write_jsonl
from .phones import PHONE_SYMBOLS


UNIT = 'arpabet_transfer_v1'
POLICY = ('Approximate cross-language articulatory code, not Mandarin IPA. '
          'Tone, front rounding and some consonant distinctions are unresolved. '
          'Pinyin options sharing one code have equal visual evidence; '
          'sequence probabilities apply to distinct code paths, not individual spellings.')

INITIALS = {
    '': (), 'b': ('B',), 'p': ('P',), 'm': ('M',), 'f': ('F',),
    'd': ('D',), 't': ('T',), 'n': ('N',), 'l': ('L',),
    'g': ('G',), 'k': ('K',), 'h': ('HH',),
    'j': ('JH',), 'q': ('CH',), 'x': ('SH',),
    'zh': ('JH',), 'ch': ('CH',), 'sh': ('SH',), 'r': ('R',),
    'z': ('T', 'S'), 'c': ('T', 'S'), 's': ('S',),
}

FINALS = {key: tuple(value.split()) for key, value in {
    'a': 'AA', 'o': 'AO', 'e': 'AH', 'ê': 'EH',
    'ai': 'AY', 'ei': 'EY', 'ao': 'AW', 'ou': 'OW',
    'an': 'AA N', 'en': 'AH N', 'ang': 'AA NG', 'eng': 'AH NG',
    'ong': 'UH NG', 'er': 'ER',
    'i': 'IY', 'ia': 'Y AA', 'ie': 'Y EH', 'iao': 'Y AW',
    'iou': 'Y OW', 'ian': 'Y EH N', 'in': 'IY N',
    'iang': 'Y AA NG', 'ing': 'IY NG', 'iong': 'Y UH NG',
    'u': 'UW', 'ua': 'W AA', 'uo': 'W AO', 'uai': 'W AY',
    'uei': 'W EY', 'uan': 'W AA N', 'uen': 'W AH N',
    'uang': 'W AA NG', 'ueng': 'W AH NG',
    'v': 'UW', 've': 'W EH', 'van': 'W EH N', 'vn': 'UW N',
    'm': 'M', 'n': 'N', 'ng': 'NG', 'hm': 'HH M', 'hng': 'HH NG',
}.items()}


def pronunciation_code(initial, final):
    # KNOWN LIMITATION: ARPABET lacks Mandarin's front rounded and apical vowels,
    # and separate alveolo-palatal/retroflex affricates. These are transfer codes;
    # the decoder exposes every colliding Pinyin syllable rather than choosing one.
    ending = (('IH',) if initial in {'z', 'c', 's'} else ('ER',)) if (
        final == 'i' and initial in {'z', 'c', 's', 'zh', 'ch', 'sh', 'r'}) else FINALS[final]
    return list(INITIALS[initial] + ending)


def inventory_groups():
    from .mandarin import _parts, syllable_inventory
    groups = {}
    for syllable in syllable_inventory():
        code = tuple(pronunciation_code(*_parts(syllable)))
        groups.setdefault(code, []).append(syllable)
    return groups


def describe():
    groups = inventory_groups()
    return dict(unit=UNIT, policy=POLICY, alphabet=PHONE_SYMBOLS,
                syllables=sum(map(len, groups.values())), distinct_codes=len(groups),
                collisions=[dict(code=list(code), pinyin_options=syllables)
                            for code, syllables in groups.items() if len(syllables) > 1])


def windowed_logits(model, inputs, window_frames):
    """Use overlapping context while emitting every observed frame exactly once."""
    hop = max(1, window_frames // 2)
    left = (window_frames - hop) // 2
    right = window_frames - hop - left
    chunks = []
    for start in range(0, inputs.shape[1], hop):
        stop = min(inputs.shape[1], start + hop)
        lo, hi = max(0, start - left), min(inputs.shape[1], stop + right)
        local = model(inputs[:, lo:hi], torch.tensor([hi - lo]))
        chunks.append(local[:, start - lo:stop - lo])
    return torch.cat(chunks, dim=1)


def window_readings(manifest, output, seconds=2.0, minimum_seconds=1.0):
    # DEFENSE: public window bounds must define a finite, nonempty interval.
    if (not math.isfinite(seconds) or not math.isfinite(minimum_seconds) or
            not 0 < minimum_seconds <= seconds):
        raise ValueError('Expected 0 < minimum_seconds <= seconds')
    rows = read_jsonl(manifest)
    # DEFENSE: a query's text/timing must never be repackaged as training support.
    if not rows or any(row['split'] not in {'train', 'calibration'} for row in rows):
        raise ValueError('Only nonempty source or calibration readings can define windows')
    input_sha256 = sha256(manifest)
    converted, count = [], 0
    for row in rows:
        spans = row['syllable_spans']
        windows = []
        for a, first in enumerate(spans):
            b = a + 1
            while b < len(spans) and spans[b]['end'] - first['start'] <= seconds:
                b += 1
            last = spans[b - 1]
            if minimum_seconds <= last['end'] - first['start'] <= seconds:
                windows.append(dict(start=first['start'], end=last['end'],
                    char_start=first['char_start'], char_end=last['char_end'],
                    text=''.join(span['text'] for span in spans[a:b])))
        # DEFENSE: a recording shorter than the requested minimum cannot supply
        # this objective; report it rather than silently omit its reading budget.
        if not windows:
            raise ValueError(f'No aligned window within requested duration: {row["id"]}')
        converted.append(dict(row, syllable_spans=windows))
        count += len(windows)
    write_jsonl(output, converted)
    return dict(recordings=len(converted), windows=count, seconds=seconds,
        minimum_seconds=minimum_seconds, input_sha256=input_sha256,
        output_sha256=sha256(output),
        budget_policy='Original whole recording IDs and durations retained; windows add no recording time')


def initialize(english_checkpoint, manifest, output, budget_seconds=300.0,
               prompt_overhead_seconds=1.0):
    from .mandarin import LABEL_VERSION
    from .mandarin_training import _load_items, _statistics, load_observation
    from .mesh_speech import PhoneReadout

    # DEFENSE: public budget controls must describe finite positive reading time.
    if (not math.isfinite(budget_seconds) or budget_seconds <= 0 or
            not math.isfinite(prompt_overhead_seconds) or prompt_overhead_seconds < 0):
        raise ValueError('Invalid reading budget')
    rows = [r for r in read_jsonl(manifest) if r['split'] == 'calibration']
    # DEFENSE: personal normalization must not silently pool people or use no person.
    if not rows or len({r['speaker'] for r in rows}) != 1:
        raise ValueError('One nonempty calibration speaker is required')
    _, _, identity = load_observation(rows[0])
    previous = torch.load(english_checkpoint, map_location='cpu', weights_only=True)
    # DEFENSE: equal feature dimensions do not make another frozen mesh encoder
    # or a linear readout compatible with the learned temporal English model.
    if (previous['schema'] != 'lip3d.mesh-speech-phone.v1' or
            previous['kind'] != 'temporal' or previous['symbols'] != PHONE_SYMBOLS or
            identity['representation'] != 'mesh_speech' or
            previous['backbone_sha256'] != identity['backbone_sha256'] or
            previous['geometry_sha256'] != identity['flame_sha256']):
        raise ValueError('Expected the temporal ARPABET readout of this exact mesh prior')
    items = _load_items(rows, UNIT, PHONE_SYMBOLS, identity)
    recorded_seconds = sum(item['seconds'] for item in items)
    reading_seconds = recorded_seconds + len(items) * prompt_overhead_seconds
    # DEFENSE: selecting many short clips must also charge their prompt overhead.
    if reading_seconds > budget_seconds + 1e-5:
        raise ValueError(f'Calibration time budget exceeded: {reading_seconds:.3f}s > {budget_seconds:.3f}s')
    wrapper = PhoneReadout('temporal')
    wrapper.load_state_dict(previous['model'], strict=True)
    model = wrapper.model
    stats = _statistics(items)
    ids = [r['id'] for r in rows]
    # The English source trainer normalized each speaker independently. Apply the
    # new person's own coordinates directly; rebasing to the pooled source mean
    # would preserve an inference function the source training did not use.
    state = dict(schema='lip3d.mandarin-ctc.v1', model=model.state_dict(),
        config=asdict(model.config), unit=UNIT, symbols=PHONE_SYMBOLS,
        label_version=LABEL_VERSION, geometry_identity=identity, frame_rate=50.0,
        stats={key: torch.from_numpy(value) if hasattr(value, 'dtype') else value
               for key, value in stats.items()},
        training_ids=ids, normalization_reading_ids=ids,
        manifest_sha256=sha256(manifest), base_sha256=sha256(english_checkpoint),
        initializer_sha256=sha256(english_checkpoint), completed_steps=0,
        transfer=dict(policy=POLICY, english_head_preserved=True,
                      english_training=previous['training'],
                      personal_gradient_updates=0, reading_seconds=reading_seconds))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / 'checkpoint.tmp.pt'
    torch.save(state, temporary)
    temporary.replace(out / 'checkpoint.pt')
    report = dict(unit=UNIT, policy=POLICY, records=len(rows), calibration_ids=ids,
        recorded_seconds=recorded_seconds, prompt_seconds=len(rows)*prompt_overhead_seconds,
        reading_seconds=reading_seconds, gradient_updates=0,
        english_checkpoint_sha256=sha256(english_checkpoint),
        checkpoint_sha256=sha256(out/'checkpoint.pt'), manifest_sha256=sha256(manifest),
        english_head_preserved=True, normalization='personal; matches per-speaker source training',
        label_collisions=describe()['collisions'])
    save_json(out/'run.json', report)
    return report
