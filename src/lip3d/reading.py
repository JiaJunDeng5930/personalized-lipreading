"""Choose reading prompts within a declared recording and prompt-time budget."""
from collections import Counter
from decimal import Decimal
import hashlib
import math

from .phones import ARPABET, text_to_phones


def phone_ngrams(text, profile):
    phones = text_to_phones(text, profile)
    return [Counter(tuple(phones[i:i + n]) for i in range(len(phones) - n + 1))
            for n in (1, 2, 3)]


def select_reading_units(rows, units, unit_labels, budget_seconds,
                         prompt_overhead_seconds=1.0, method='coverage', seed=6143):
    budget = Decimal(str(budget_seconds))
    overhead = Decimal(str(prompt_overhead_seconds))
    # DEFENSE: the public budget and per-prompt allowance must define finite time.
    if not budget.is_finite() or budget <= 0 or not overhead.is_finite() or overhead < 0:
        raise ValueError('Reading budget must be positive and prompt overhead nonnegative')
    # DEFENSE: an empty candidate split cannot produce calibration material.
    if not rows:
        raise ValueError('No calibration reading candidates')
    durations = [Decimal(str(row['duration_seconds'])) for row in rows]
    # DEFENSE: externally supplied zero/negative/NaN durations invalidate the time budget.
    if any(not duration.is_finite() or duration <= 0 for duration in durations):
        raise ValueError('Candidate duration_seconds must be finite and positive')
    # DEFENSE: punctuation-only candidate text yields no supervised phoneme target.
    if any(not unit[0] for unit in units):
        raise ValueError('Calibration reading must contain pronounced words')
    available = [set().union(*(unit[n] for unit in units)) for n in range(len(unit_labels))]
    costs = [duration + overhead for duration in durations]
    tie_order = sorted(range(len(rows)), key=lambda i: hashlib.sha256(
        f'{seed}:{rows[i]["id"]}'.encode()).digest())
    counts = [Counter() for _ in unit_labels]
    selected = []
    elapsed = Decimal(0)
    remaining = tie_order
    while remaining:
        eligible = [i for i in remaining if elapsed + costs[i] <= budget]
        if not eligible:
            break
        if method == 'coverage':
            def gain_per_second(i):
                # Equal total weight per n-gram order prevents numerous triphones
                # from overwhelming individual phones; log rewards useful repetition.
                gain = sum(sum(math.log1p(counts[n][gram] + count)
                               - math.log1p(counts[n][gram])
                               for gram, count in units[i][n].items()) / len(available[n])
                           for n in range(len(unit_labels)) if available[n])
                return gain / float(costs[i])
            chosen = max(eligible, key=gain_per_second)
        elif method == 'random':
            chosen = eligible[0]
        else:
            # DEFENSE: direct Python callers can provide a method outside the CLI choices.
            raise ValueError('Unknown reading selection method')
        selected.append(chosen)
        elapsed += costs[chosen]
        for n in range(len(unit_labels)):
            counts[n].update(units[chosen][n])
        remaining = [i for i in remaining if i != chosen]
    # DEFENSE: a budget shorter than every recording must not report a usable plan.
    if not selected:
        raise ValueError('Reading budget cannot fit one candidate and its prompt overhead')
    selected_rows = [dict(rows[i], split='calibration') for i in selected]
    recording = sum((durations[i] for i in selected), Decimal(0))
    coverage = {}
    for n, label in enumerate(unit_labels):
        coverage[label] = dict(
            available=len(available[n]), selected=len(counts[n]),
            coverage_fraction=len(counts[n]) / len(available[n]) if available[n] else None,
            counts={' '.join(gram): count for gram, count in sorted(counts[n].items())},
            missing=[' '.join(gram) for gram in sorted(available[n] - counts[n].keys())],
        )
    report = dict(
        schema='lip3d.calibration-reading.v1', method=method, seed=seed,
        candidate_count=len(rows), selected_count=len(selected), selected_ids=[r['id'] for r in selected_rows],
        budget_seconds=float(budget), recording_seconds=float(recording),
        prompt_overhead_seconds=float(overhead), total_prompt_seconds=float(overhead * len(selected)),
        planned_seconds=float(elapsed), remaining_seconds=float(budget - elapsed),
        timing_basis='Declared recording duration plus a declared allowance for each displayed prompt; not measured user completion time',
        coverage=coverage,
        objective=('Sum over unit groups of mean log(1 + occurrence count); greedy gain per planned second'
                   if method == 'coverage' else 'Seeded SHA-256 order, accepting each reading that fits the remaining budget'),
    )
    return selected_rows, report


def select_readings(rows, budget_seconds, prompt_overhead_seconds=1.0,
                    profile='english', method='coverage', seed=6143):
    units = [phone_ngrams(row['text'], profile) for row in rows]
    selected, report = select_reading_units(
        rows, units, ('phonemes', 'biphones', 'triphones'), budget_seconds,
        prompt_overhead_seconds, method, seed)
    selected_phones = set(report['coverage']['phonemes']['counts'])
    available_phones = selected_phones | set(report['coverage']['phonemes']['missing'])
    report.update(
        profile=profile, inventory_phonemes=len(ARPABET),
        missing_inventory_phonemes=sorted(set(ARPABET) - selected_phones),
        unavailable_inventory_phonemes=sorted(set(ARPABET) - available_phones),
        objective=('Sum over phoneme/biphone/triphone orders of mean log(1 + occurrence count); greedy gain per planned second'
                   if method == 'coverage' else report['objective']),
    )
    return selected, report
