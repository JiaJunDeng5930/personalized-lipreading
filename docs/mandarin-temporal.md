# Training the parallel Mandarin candidate

This candidate evaluates whether more complete sentence-level optimization can
improve the personalized 3D-motion recognizer within a CPU budget. It uses the
same identified motion caches, pronunciation inventory, calibration budget,
posterior export and scoring CLI as the recurrent model.

```bash
PYTHONPATH=src python scripts/mandarin.py --threads 1 train \
  --manifest source.jsonl --output runs/source \
  --architecture temporal --source-normalization speaker \
  --width 64 --layers 2 --steps 3000 --batch-size 8

PYTHONPATH=src python scripts/mandarin.py --threads 1 train \
  --manifest calibration.jsonl --output runs/personal \
  --base runs/source/checkpoint.pt --budget-seconds 300 \
  --steps 1000 --batch-size 8

PYTHONPATH=src python scripts/mandarin.py --threads 1 predict \
  --manifest query.jsonl --checkpoint runs/personal/checkpoint.pt \
  --output runs/query

PYTHONPATH=src python scripts/mandarin.py evaluate \
  --manifest references.jsonl --predictions runs/query/predictions.jsonl \
  --output runs/query-pronunciation.json
```

Architecture and source normalization are inferred from `--base` or
`--initialize`; explicitly requesting different values raises an error. Source
and calibration manifests retain the existing `train` and `calibration` splits.
Prediction only uses identifiers and identified 3D observation paths.
Continuing a personal checkpoint requires exactly the same reading identities,
so repeated optimization cannot silently add another uncounted reading session.

`--layers` counts dilation cycles for the temporal model. The default two cycles
cover 61 input frames, or 2.44 seconds at the raw geometry's 25 Hz, including
1.2 seconds of future context. The parameters are a measured candidate, not a
claim that this context is optimal. Checkpoint metadata contains the exact
configuration and source normalization policy.

For personal normalization, every observation statistic comes from the budgeted
calibration readings. Source statistics use each source speaker's training
recordings. A source checkpoint also stores pooled training statistics for its
uncalibrated diagnostic entry point; the intended workflow calibrates it before
using a new speaker.

Evaluate calibration fit separately from unseen-sentence pronunciation. The
final engineering target is Chinese character error after a reader that has not
seen the references interprets the exported evidence. Pronunciation error and
calibration fit are useful diagnostics, and neither substitutes for that target.

The existing finite lexicon beam can omit a legal greedy path. In this actual
run, calibration greedy initial/final error reached zero after 1,000 updates,
while the lexicon path still inserted units. Inspect the exported greedy unit
metric alongside syllable beam error when diagnosing fitting. Unseen-sentence
error remained high in both outputs; this candidate is not a successful
personalized recognizer or a replacement for the development-selected baseline.

Run the black-box lifecycle with an actual motion fixture containing a source
speaker, two distinct calibration readings from a new speaker, and a label-free
query:

```bash
LIP3D_MANDARIN_REAL_MANIFEST=real_source_calibration_query.jsonl \
  PYTHONPATH=src python -m pytest tests/test_mandarin_cli.py \
  tests/test_mandarin_calibration_budget_cli.py -q
```
