# Feature-composed IPA candidate

This candidate exposes phonological distinctions as explicit output-layer
coordinates while keeping the shared 3D-motion, temporal CTC, and personal
calibration interfaces. It is an experimental recognizer, not a claim that
invisible articulators can be measured from a front camera.

The [trained candidate and matched control](../checkpoints/ipa/articulatory/README.md)
are included. Their manifest records the actual adaptation results and the
rejected one-scalar aspiration intervention. This candidate was not selected as
the best recognizer by the wider experiment.

## Public workflow

```sh
python scripts/mandarin.py --threads 1 train \
  --manifest source.jsonl --output runs/articulatory-warmup \
  --unit ipa --architecture articulatory --source-normalization speaker \
  --steps 1600 --batch-size 8 --lr 0.001

python scripts/phone_meta.py --threads 1 train \
  --manifest source.jsonl --initialize runs/articulatory-warmup/checkpoint.pt \
  --output runs/articulatory-meta --method first-order-maml \
  --episodes 200 --budget-seconds 180 --inner-steps 8 --query-size 4 \
  --inner-batch-size 4 --inner-lr 0.001 --lr 0.0003

python scripts/phone_meta.py --threads 1 adapt \
  --manifest personal-reading.jsonl \
  --initialize runs/articulatory-meta/checkpoint.pt \
  --output runs/personal --steps 32 --budget-seconds 180

python scripts/mandarin.py --threads 1 predict \
  --manifest unseen-motion.jsonl --checkpoint runs/personal/checkpoint.pt \
  --output runs/predictions
```

The selected reading budget includes one second per prompt. Source training
uses different speakers from the personal calibration/query person. The
episodic trainer evaluates new recordings after support-only normalization and
inner updates; the `supervised` method is the matched-gradient-count control.
Source warm-up avoids interpreting a blank-only random initialization as a
failure of personal learning.

## What can be inspected and edited

```sh
python scripts/phone_features.py inventory --output feature-codebook.json
python scripts/phone_features.py confusions \
  --manifest references.jsonl --predictions runs/predictions/predictions.jsonl \
  --output confusion-counts.json
python scripts/phone_features.py explain \
  --checkpoint runs/personal/checkpoint.pt --manifest unseen-motion.jsonl \
  --positive 'pʰ' --negative 'p' --output aspiration-traces
python scripts/phone_features.py edit \
  --checkpoint runs/personal/checkpoint.pt --feature sg --value 1 \
  --scale 0.5 --output edited-checkpoint.pt
```

`explain` exports per-frame contributions, their sum, both phone probabilities,
all factor scores, and timestamps. Its residual measures the numerical agreement
between the sum and the actual model log-odds difference. It needs only query
motion, not transcripts or audio. `confusions` is a separate labeled diagnostic;
its edit alignments describe errors and do not establish their cause.

`edit` changes only the named factor's output weight row and bias, records the
parent checkpoint hash, and saves an ordinary recognizer checkpoint. For width
64, one row means 65 scalars. Run the standard prediction/evaluation commands
again to assess the actual effect; the command does not assert an improvement.

## Mathematical scope

Let `D` be the fixed independent feature design matrix and `u(h)` the learned
factor scores at hidden state `h`. The conditional segment scores are `D u(h)`.
For two nonblank segments `p` and `q`,

\[
\log P(p\mid h)-\log P(q\mid h)
=\sum_j (D_{pj}-D_{qj})u_j(h).
\]

The blank factor and softmax normalizer cancel in this difference. The codebook
has full column rank after centering on its first phone, so these score
coordinates are identifiable from the conditional phone odds. They are not
independent marginal probabilities of physical articulator states. In
particular, the representation's nasal feature is dependent on other retained
columns within this inventory and has no separately trainable output row.

The resource encoding itself also limits interpretation. In the pinned table,
`/a/` and `/ɑ/` differ only in `delrel=-1/0`, while both have `back=+1`.
Their score decomposition is mathematically exact but does not show delayed
release causing a vowel error. Inspect the codebook values before assigning a
physical meaning to a contribution. The three feature values are categories;
zero denotes an unspecified state rather than a numeric midpoint.

The model uses the project's broad dictionary IPA segments. Tone and syllable
boundaries are absent; phonetic error is an intermediate diagnostic, and only
blindly decoded Chinese text defines the end-to-end text error.

The architecture choice and limitations are recorded in
[ADR 0034](adr/0034-articulatory-ipa-output.md). The installed phonetic resource is
[PanPhon 0.22.2](https://github.com/dmort27/panphon).
