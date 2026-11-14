"""Choose a short Mandarin reading session using the recognizer's own units."""
from collections import Counter

from .mandarin import pronunciation, symbols, text_tokens
from .reading import select_reading_units


def select_mandarin_readings(rows, budget_seconds, prompt_overhead_seconds=1.0,
                            strategy='coverage', seed=6143, unit='ipa'):
    # DEFENSE: a supplied candidate manifest can combine different people's recordings;
    # one personal reading budget cannot supervise several identities.
    if not rows or len({row['speaker'] for row in rows}) != 1:
        raise ValueError('One nonempty calibration candidate speaker required')
    tokens = [text_tokens(row['text'], unit) for row in rows]
    unit_key = 'ipa_segments' if unit == 'ipa' else 'initial_final_units'
    units = [[Counter(tuple(sequence[i:i + n])
                      for i in range(len(sequence) - n + 1)) for n in (1, 2, 3)]
             for sequence in tokens]
    selected, report = select_reading_units(
        rows, units, (unit_key, 'adjacent_pairs', 'adjacent_triples'),
        budget_seconds, prompt_overhead_seconds, strategy, seed)
    chosen = set(report['coverage'][unit_key]['counts'])
    available = chosen | set(report['coverage'][unit_key]['missing'])
    inventory = set(symbols(unit)[1:])
    pronunciations = [item for row in selected for item in pronunciation(row['text'])]
    report.update(
        schema='lip3d.mandarin-calibration-reading.v1',
        language='zh-CN', speaker=rows[0]['speaker'], strategy=strategy,
        unit=unit, inventory_units=len(inventory),
        missing_inventory_units=sorted(inventory - chosen),
        unavailable_inventory_units=sorted(inventory - available),
        selected_syllables=dict(sorted(Counter(p['pinyin'] for p in pronunciations).items())),
        selected_lexical_tones=dict(sorted(Counter(str(p['tone']) for p in pronunciations).items())),
        pronunciation_policy='Shared Mandarin phrase lexicon; lexical tones reported but not used as visually observed labels',
        limitation='Offline selection of existing whole recordings. Actual future reading time and pronunciation must be measured when recording.',
    )
    return selected, report
