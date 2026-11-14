# Mandarin personal reading selection

Use a pool of **one person's** complete known recordings that is disjoint from
the evaluation sentences. Each JSONL candidate has `id`, `speaker`,
`split=calibration_candidate`, `text`, and `duration_seconds`. The duration is the
whole video's duration. Other fields, including `video` and `features`, pass
through to the selected manifest.

```bash
PYTHONPATH=src python scripts/select_mandarin_calibration.py \
  --manifest work/candidates.jsonl --output work/reading \
  --budget-seconds 180 --prompt-overhead-seconds 1 --strategy coverage --unit ipa
```

The output contains:

- `manifest.jsonl`: selected records with `split=calibration` for training.
- `reading.txt`: ordered Chinese sentences, dictionary pinyin, and recorded durations.
- `selection.json`: selected identities, duration and prompt costs, phonetic
  context counts, missing inventory units, and lexical tone counts.

The plan's total is the sum of recorded seconds plus one prompt allowance per
selected row. When collecting new video, measure actual elapsed time and actual
pronunciation. A plan based on existing recordings is an offline simulation of
prescribed reading; it is not evidence of a newly completed five-minute session.

For the control, use `--strategy random --seed 6143`. It orders candidates by a
seeded SHA-256 key, accepting each complete recording that fits the remaining
budget. Both strategies have the same maximum total time; their remaining
fractions of a second can differ. Reordering a manifest cannot change either
selection. Only the specified candidate split affects the plan.

The coverage strategy defaults to the recognizer's IPA segment sequence,
including consecutive contexts across syllable boundaries. It favors new and
underrepresented speech units per second while retaining diminishing value for
repetition. `selection.json` records the target unit, covered IPA segments and
missing inventory segments. `--unit initial_final` reproduces earlier selection
experiments. The reading sheet's Pinyin is a pronunciation aid for the reader;
it is not the IPA recognizer's training target. The report includes tones without
treating lexical tones as measured visual evidence. A dictionary's
polyphonic-character choice can differ from the actual recording; correct the
calibration transcript when that happens.

The command selects recordings and reports their exposure; it does not measure
recognition accuracy. `coverage` is an experimental candidate, not an established
recommendation over `random`. Choose a production strategy only after a matched
recognition comparison on held-out development sentences. Increased coverage
alone cannot establish lower transcription error.
