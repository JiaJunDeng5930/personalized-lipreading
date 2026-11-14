# Learn an IPA base for bounded personal calibration

The base is trained on the pronunciation of new sentences **after** learning
from a short reading session. A task has one speaker and disjoint support and
query recordings. Both sets use statistics estimated only from support motion.
The support recordings' full duration plus prompt overhead must fit the budget.

The new commands reuse identified FLAME observations, IPA targets, the temporal
recognizer, CTC loss, and the ordinary prediction and phone-scoring commands.
`source.jsonl` contains `split=train` rows from at least two source speakers;
`calibration.jsonl` contains `split=calibration` rows for one new speaker.

## Train the initialization

The measured random-initialization meta learner collapsed to mostly blank CTC
outputs. Use a shared source-only supervised stage before comparing continued
supervised learning with the post-calibration objective:

```bash
PYTHONPATH=src python scripts/mandarin.py --threads 1 train \
  --manifest source.jsonl --output runs/initial --unit ipa \
  --architecture temporal --source-normalization speaker --steps 0

PYTHONPATH=src python scripts/phone_meta.py --threads 1 train \
  --manifest source.jsonl --initialize runs/initial/checkpoint.pt \
  --output runs/supervised --method supervised --episodes 400 \
  --budget-seconds 180 --query-size 4 --inner-steps 8 \
  --inner-batch-size 4 --inner-lr .001 --lr .0003

PYTHONPATH=src python scripts/phone_meta.py --threads 1 train \
  --manifest source.jsonl --initialize runs/supervised/checkpoint.pt \
  --output runs/meta --method first-order-maml --episodes 200 \
  --budget-seconds 180 --query-size 4 --inner-steps 8 \
  --inner-batch-size 4 --inner-lr .001 --lr .0003 --seed 7621
```

The first call creates a random model with the specified representation and IPA
inventory; it performs no optimization. The second learns basic CTC alignment on
source speakers. The third uses first-order MAML. Each outer update follows
these operations:

1. Select query recordings from one source speaker, then fill a support set from
   that speaker's remaining recordings within the reading budget.
2. Copy the current base and run the configured personal updates on support.
3. Calculate the query gradient at the adapted parameters.
4. Apply that gradient to the base, omitting derivatives through the inner optimizer.

`--inner-trainable head` restricts personal updates to the final classifier.
The outer query gradient still trains the whole base. The default `all` permits
updates to every parameter during personal calibration.

`--method supervised` provides the measured control: it updates the base directly
on the same support minibatches and query batch. Both methods use the same number
of backward passes per task, `inner_steps + 1`; optimizer learning rates and
parameter persistence differ as recorded in `run.json`. This comparison matches
source recordings, initialization, task sampling and gradient-evaluation count,
not every possible notion of optimization budget.

## Calibrate and predict

```bash
PYTHONPATH=src python scripts/phone_meta.py --threads 1 adapt \
  --manifest calibration.jsonl --initialize runs/meta/checkpoint.pt \
  --output runs/personal

PYTHONPATH=src python scripts/mandarin.py --threads 1 predict \
  --manifest query.jsonl --checkpoint runs/personal/checkpoint.pt \
  --output runs/prediction

PYTHONPATH=src python scripts/mandarin.py evaluate --unit ipa \
  --manifest private_references.jsonl \
  --predictions runs/prediction/predictions.jsonl \
  --output runs/phone-error.json
```

Calibration uses the source checkpoint's inner update count, learning rate,
trainable parameters and budget unless `--steps` or `--budget-seconds` explicitly
overrides the corresponding measurement condition. Repeated personal training
must retain the same reading IDs. Query prediction only consumes observation
paths and IDs. The exported IPA candidates can be given to a reader that has not
seen the references; Chinese text error remains the complete-chain criterion.

To measure the effect of gradient updates separately from personal normalization,
use the common `mandarin.py train --steps 0 --base ... --unit ipa` command on the
same readings. This still consumes the reading budget to estimate statistics.

## Inspect what changed

`episodes.jsonl` records the speaker, disjoint IDs, actual support time, support
frame count and normalization statistics for each task. `query_before` and
`query_after` include CTC loss, greedy phone error, output length, blank fraction
and frame entropy. Phone error uses the same universal IPA segment inventory as
training, without a sentence or syllable lexicon.

The trace also records inner gradient norms, query gradient norm and update norms
for the input projection, every temporal block and the output head. For the
meta-learning condition, `inner_update_query_gradient_alignment` contains each
parameter group's dot product and cosine between the support update and the
query gradient. These are local first-order diagnostics, not causal proofs about
individual neurons. Exact weight interventions belong in a separate experiment.

Lower CTC loss alone does not establish better recognition: changing logit scale
can change that loss while preserving the decoded sequence. Select source and
personal configurations using held-out phone error, then measure blind text error.
The delivered experiment records CTC, IPA error and every evaluated condition;
its model card distinguishes these diagnostics from complete-chain text error.

The delivered weights, frozen recipe, full development comparison and scope are
described in [the checkpoint model card](../checkpoints/ipa/meta/README.md).
