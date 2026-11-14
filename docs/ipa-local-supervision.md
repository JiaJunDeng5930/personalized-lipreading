# Local supervision before short personal calibration

Sentence CTC can improve without learning a transferable correspondence between
short facial movements and individual pronunciation units. The observed gap
between fitting a person's reading material and recognizing that person's new
sentences motivates this controlled source-training comparison.

The experiment reuses the ordinary Mandarin trainer's aligned-window loss. An
audio aligner locates the known source transcript's syllables; the shared phrase
pronunciation resource converts their targets into IPA segments. The model still
sees only FLAME expression and jaw motion. These intervals constrain source
learning and are absent from query inference.

Using richer audio supervision to train visual recognition has precedent in
[ASR is all you need](https://www.robots.ox.ac.uk/~vgg/research/asr_is_all_you_need/)
and [Hearing Lips](https://arxiv.org/abs/1911.11502). This experiment uses known
short intervals, rather than claiming to reproduce their distillation methods.
The intervals are automatic alignment observations, not verified phoneme
boundaries; multiple IPA segments remain aligned by CTC within each interval.

## Run the comparison

`source_aligned.jsonl` contains the same source recordings as `source.jsonl`,
with the existing `syllable_spans` field added. Both conditions start from the
same speaker-normalized IPA source checkpoint. Create separate output paths:

```bash
python scripts/mandarin.py --threads 1 train \
  --manifest source_aligned.jsonl --initialize source_initial.pt \
  --output runs/whole/source --unit ipa --steps 600 \
  --batch-size 8 --lr .0003 --seed 7801 --span-weight 0

python scripts/mandarin.py --threads 1 train \
  --manifest source_aligned.jsonl --initialize source_initial.pt \
  --output runs/local/source --unit ipa --steps 600 \
  --batch-size 8 --lr .0003 --seed 7801 --span-weight 1
```

The local condition adds two short intervals per selected sentence. It retains
the complete sentence loss. Both use the same data, initialization and number of
updates; the local condition performs additional short-window computation. The
trainer's source sampling stream also samples the intervals, so equal seeds do
not imply identical source minibatches after the first update.

For each condition, train the initialization against new sentences after a
bounded reading session:

```bash
python scripts/phone_meta.py --threads 1 train \
  --manifest source.jsonl --initialize runs/local/source/checkpoint.pt \
  --output runs/local/meta --method first-order-maml --episodes 120 \
  --budget-seconds 180 --query-size 4 --inner-steps 8 \
  --inner-batch-size 4 --inner-lr .001 --lr .0003 --seed 7802

python scripts/phone_meta.py --threads 1 adapt \
  --manifest calibration_180.jsonl --initialize runs/local/meta/checkpoint.pt \
  --output runs/local/personal --budget-seconds 180 --steps 32

python scripts/mandarin.py --threads 1 predict \
  --manifest query.jsonl --checkpoint runs/local/personal/checkpoint.pt \
  --output runs/local/prediction --beam 8 --top-n 3

python scripts/mandarin.py evaluate --unit ipa \
  --manifest private_references.jsonl \
  --predictions runs/local/prediction/predictions.jsonl \
  --output runs/local/score.json
```

Repeat the same meta-training and personal commands for the whole-sentence
condition. Meta tasks, reading IDs and personal update recipes match between the
two conditions. The delivered comparison uses 8, 32 and 128 personal updates
and charges the full selected recordings plus prompt time once per person.
It compares greedy IPA error on new sentences; support loss and source loss are
diagnostics. Full-chain Chinese text error requires an additional blind reader.

## Delivered measurements

`checkpoints/ipa/aligned/` contains the learned project weights and provenance.
The release evidence at `results/ipa/aligned/` contains the fixed protocol,
public commands, source and task traces, personal runs, query predictions,
posteriors and scores. No query audio or text enters training or prediction.
These artifacts document the tested local-supervision condition; a result from
this bounded comparison does not establish the effect of every possible audio
alignment method or every loss weighting.
