# 0046 — Use whole-video visual attention as an IPA control

## Status

The whole-video CTC control is available through `scripts/duration_ipa.py`.
Its development results justify using it as a comparison for visual context
and IPA decoders. The blind reading of its IPA rarely recovered a complete
reference fact.

## Visual context and IPA

Each input video bounds the visual support of this encoder. Relative-position
attention can read any observed mouth feature within that recording. Its
computational blocks divide the queries of each attention layer. Every block
receives the same complete set of keys, values and relative offsets.

The capture command records the appearance stem digest and the frame clock.
The CTC encoder uses the existing timeline subdivision at camera gaps. It
excludes missing observations from attention keys and temporal convolution
inputs. Available observations can still contribute to the prediction at an
unobserved position. A recording with no usable appearance produces a failed
prediction.

The personal checkpoint contains a CTC readout fitted to known IPA from one
speaker. It identifies the source checkpoint and the recordings used to fit
it. Prediction uses only appearance observations and their timestamps.
Each frame has a normalized CTC distribution over broad Mandarin IPA segments
and blank. Candidate probabilities sum all their CTC alignments. The posterior
file retains the complete distribution, including paths outside the candidate
list. [ADR 0035](0035-visual-evidence-and-language-priors.md)

## Reproduce the control

Use the corresponding archived ViSpeR visual, adapter, direct IPA and
appearance stem weights. The import command folds the trained adapters into
the visual projections and stores the archived blank intercept in the
trainable IPA readout bias.

```bash
python scripts/duration_ipa.py context-ctc-import \
  --visual visper_vsr_base.pth --adapter adapter.pt \
  --ipa source-updated.pt --stem public-stem.pt --blank-bias-offset=-0.5 \
  --output source-ipa.pt
python scripts/duration_ipa.py capture --manifest query-videos.jsonl \
  --landmarks face_landmarker.task --appearance-only --stem public-stem.pt \
  --output query-observations
python scripts/duration_ipa.py context-ctc-adapt \
  --manifest known-observations/manifest.jsonl --checkpoint source-ipa.pt \
  --output personal-ipa.pt
python scripts/duration_ipa.py context-ctc-predict \
  --manifest query-observations/manifest.jsonl --checkpoint source-ipa.pt \
  --personal personal-ipa.pt --output query-ipa
```

Capture known readings with the same stem. Give the calibration manifest a
speaker and the known IPA units or Mandarin text for each recording. Give each
query the corresponding speaker and a disjoint recording ID. The prediction
manifest links each query to its saved CTC posterior. Use
`scripts/ipa_evidence.py export` to export a complete anonymous distribution.

With 17 known readings from speaker 158, the fixed original 20 native-rate
queries had 956 IPA edits with 1.6 seconds on each side of the prediction
block and 774 with whole-video attention, over 2,315 reference segments.
On a further 12 disjoint recordings from that speaker, the two settings
had 499 and 405 edits over 1,187 segments. The public whole-video prediction
command reproduced all 32 top sequences. Trials used a toneless reference
inventory. The local experiment records include source lineage, input and
prediction hashes, paired scores and the blind assessment.
