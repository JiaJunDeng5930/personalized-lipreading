# Mandarin pronunciation transfer

This experimental initializer retains the project's learned English articulation
head. Its Mandarin units are explicitly approximate transfer codes, not Mandarin
IPA. Use the ordinary Mandarin commands for training, prediction and evaluation.

```bash
python scripts/mandarin_phone_transfer.py inventory

python scripts/mandarin_phone_transfer.py initialize \
  --english-checkpoint checkpoints/mesh_speech_tfhp_source.pt \
  --manifest calibration_mesh.jsonl --output work/transfer \
  --budget-seconds 300

python scripts/mandarin.py train \
  --manifest calibration_mesh.jsonl --base work/transfer/checkpoint.pt \
  --output work/personal --unit arpabet_transfer_v1 \
  --steps 200 --lr 0.0003

python scripts/mandarin.py predict \
  --manifest query_mesh.jsonl --checkpoint work/personal/checkpoint.pt \
  --output work/prediction

python scripts/mandarin.py evaluate \
  --manifest private_references.jsonl \
  --predictions work/prediction/predictions.jsonl \
  --unit arpabet_transfer_v1 --output work/pronunciation_metrics.json
```

Use the [shared Mandarin observation format](mandarin.md). Both `features` and
`mesh_features` are required for this initializer: the latter is the real frozen
mesh prior output, bound to the former's FLAME motion. The donor must be the
temporal English readout of the same frozen backbone and FLAME decoder.

Initialization performs **zero gradient updates**, but it does consume the
selected personal reading to estimate mean and scale. The full recording time
plus the configured prompt overhead is charged. Calling it zero-shot would be
misleading. Subsequent adaptation must use the same recording IDs.

The `inventory` command is the authoritative mapping inspection: it reports all
fixed alias groups. For example, English has no front rounded vowel equivalent
to Mandarin ü. A shared code can therefore leave alternatives such as `lu` and
`lv`. The output includes `pinyin_options` for each syllable slot and, when found,
`alternative_segmentations` for the same full code path. Preserve these fields
when asking an ordinary language model to recover Chinese text.

CTC probabilities describe distinct transfer-code sequences. They do not assign
probabilities among aliased Pinyin spellings. The candidate's `pinyin` field uses
the first spelling only for display. Accordingly, the public pronunciation
scorer labels its syllable error as a first-spelling diagnostic. Its unit error
counts the approximate codes. Neither is the final Chinese text error metric.

`greedy_tokens` retains unconstrained ARPABET evidence. `greedy_pinyin` is null
because an unsegmented, many-to-one code path cannot be inverted uniquely.
Complete frame posteriors remain available for another decoder.

## Bounded context comparison

The English temporal head saw short GRID recordings. The second bounded
experiment uses actual calibration alignment to group consecutive syllables into
roughly two-second spans, and uses overlapping context of that size at query
time. Query windows follow the video clock alone. Their center regions partition
the recording, so concatenation emits every frame once.

```bash
python scripts/mandarin_phone_transfer.py windows \
  --manifest aligned_calibration_mesh.jsonl \
  --output calibration_windows.jsonl --seconds 2 --minimum-seconds 1

python scripts/mandarin.py train \
  --manifest calibration_windows.jsonl --base work/transfer/checkpoint.pt \
  --output work/window_personal --unit arpabet_transfer_v1 \
  --steps 200 --span-warmup-steps 200 --lr 0.0003

python scripts/mandarin.py predict \
  --manifest query_mesh.jsonl --checkpoint work/window_personal/checkpoint.pt \
  --output work/window_prediction --window-seconds 2
```

Training's existing 80 ms context margin extends each aligned span slightly;
this is approximate duration matching, not an assertion of identical contexts.
The full original recordings and their prompt overhead remain the charged
reading material. The `windows` command does not create artificial independent
recordings or access any query alignment. `--window-seconds` controls only the
small readout; it does not establish a streaming latency guarantee for the
upstream frozen mesh encoder.

The source English temporal head learned GRID's short, restricted sentences.
The frozen mesh encoder has a different pretraining scope. Preserving its head
does not by itself demonstrate general Mandarin recognition; measure the blind
text result on new sentences after the prescribed reading.
