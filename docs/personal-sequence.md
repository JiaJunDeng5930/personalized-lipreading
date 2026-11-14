# Learn a personal update from short Mandarin readings

`scripts/learn_personal_sequence.py` trains the adaptation procedure on source
speakers, calibrates a new speaker from known readings, and exports IPA CTC
probabilities for unseen recordings. The training task uses different support
and query sentences from the same source speaker. The query loss is evaluated
after the personal update.

This is an experimental comparison with the existing temporal checkpoint. It
has not improved that checkpoint's best development sequence probability or
reached the project's 5% text-error target. The design reasons are recorded in
[ADR 0039](adr/0039-personal-sequence-adaptation.md).

## Prepare readings

Use one JSON object per line. A known-reading record has these fields:

```json
{"id":"reading_001","speaker":"person_01","features":"motion/reading_001.npz","duration_seconds":5.0,"text":"请把这句话读出来。"}
```

`features` points to the project's 3D motion file accepted by `load_motion`.
The loader resamples motion to 25 Hz. Text is converted to the existing
Mandarin IPA inventory. No audio teacher or phone timestamps are required.

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1

python scripts/learn_personal_sequence.py prepare \
  --manifest source.jsonl --output prepared/source.pt
python scripts/learn_personal_sequence.py prepare \
  --manifest calibration.jsonl --output prepared/calibration.pt
```

The calibration budget is 180 seconds by default, including one second to
present each reading. The observed motion durations come from
`duration_seconds`. Source training needs enough recordings per speaker to
reserve four different query recordings and a nonempty support set.

## Train and compare the update rules

Initialize from the existing `whole_plus_local_meta.pt` temporal checkpoint.
The default full update changes the visual encoder and readout weights while
keeping the readout class biases shared. Its source training learns a positive
multiplier for each parameter tensor's output channel.

```bash
python scripts/learn_personal_sequence.py train \
  --prepared prepared/source.pt \
  --initialize checkpoints/ipa/aligned/whole_plus_local_meta.pt \
  --output runs/full --tasks 64
```

To compare fixed multipliers under the same training tasks and random seed,
run the same command with `--modulation-learning-rate 0` and a different
output directory. Both runs use 32 personal optimization steps at a learning
rate of 0.001. The source query loss updates the initialization and, when
enabled, the multipliers.

The retained hidden-gain comparison uses a 16-dimensional personal vector.
These arguments reproduce its training schedule:

```bash
python scripts/learn_personal_sequence.py train \
  --prepared prepared/source.pt \
  --initialize checkpoints/ipa/aligned/whole_plus_local_meta.pt \
  --output runs/hidden --tasks 160 \
  --parameterization hidden --code-dimension 16 \
  --inner-steps 8 --code-learning-rate 0.2 --code-penalty 0.001 \
  --modulation-learning-rate 0.001
```

Adding `--output-frames 2` trains two distinct latent readout positions per
observed frame. Motion is still measured once at 25 Hz. This comparison tests
the effect of a finer latent clock; it does not create additional visual
observations.

## Calibrate, predict, and evaluate

```bash
python scripts/learn_personal_sequence.py adapt \
  --prepared prepared/calibration.pt \
  --checkpoint runs/full/checkpoint.pt \
  --output runs/person --steps 32
python scripts/learn_personal_sequence.py predict \
  --manifest query.jsonl --checkpoint runs/person/checkpoint.pt \
  --output runs/predictions
python scripts/learn_personal_sequence.py evaluate \
  --prediction-directory runs/predictions \
  --references query_references.jsonl --output runs/score.json
```

Prediction records need only `id` and `features`; no query text is read by
`predict`. Evaluation references contain `id` and `text`. Evaluation reports
exact CTC negative log likelihood per reference phone and the edit rate of
the greedy collapsed path. A greedy path can delete many uncertain phones
even when the full distribution assigns the correct output length, so retain
the probability arrays when passing results to a text reconstruction model.

Each predicted `.npz` contains `log_probs`, `symbols`, and `timestamps`.
`log_probs` has shape `(latent_positions, 43)`, including CTC blank at index 0.
These are CTC posterior probabilities learned from natural readings; they
are not certified as visual likelihoods under a uniform phone prior. Separate
positions also do not constitute an independent list of phone events: CTC
still collapses repeated states and removes blanks.

For another observation extractor, reuse the Python entry point:

```python
from lip3d.personal_sequence import predict_motion

# Each item is (recording_id, raw_coordinates, observed_timestamps).
predict_motion(observations, "runs/person/checkpoint.pt", "runs/predictions")
```

The raw coordinates must already be sampled at 25 Hz, and their dimension
must match the checkpoint. This entry point uses the same personal
normalization, model, CTC export, and evaluator as the manifest command.
