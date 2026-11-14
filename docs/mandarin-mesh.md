# Mandarin recognition with a transferred 3D speech prior

This experimental route transfers the frozen THUNDER TFHP mesh encoder and the
delivered English temporal readout into Mandarin. Chinese source training learns
a new pronunciation output layer and updates the small temporal readout. Personal
calibration uses the same recorded-reading budget as the direct-motion baseline.
The frozen encoder observes genuine FLAME mouth vertices reconstructed from SMIRK
expression and jaw coefficients.

The initialization artifact has zero Chinese training updates. Train and calibrate
it before evaluating recognition. Toneless pronunciation error and Chinese text
error have different denominators; only a blind text reconstruction measures the
last conversion in the user's requested chain.

## Measured development result

The delivered pilot used the fixed 160-record subset of eight Chinese source
speakers. It transferred the English temporal readout, performed 100 Chinese
source updates, then calibrated speaker 175 for 200 updates. The personal reading
plan contains 25 recordings: 274.32 seconds of video plus 25 seconds of prompt
overhead, totaling 299.32 seconds. The same 20 unseen queries were used for both
conditions.

| Condition | Syllable errors / 938 | Syllable error rate | Initial/final errors / 1,755 |
| --- | ---: | ---: | ---: |
| Before personal calibration | 900 | 95.9488% | 1,540 (87.7493%) |
| After personal calibration | 893 | 95.2026% | 1,562 (89.0028%) |

After calibration, 707 of the syllable errors were deletions. The legal decoder
produced only 231 syllables across the 20 queries. The unmodified greedy output
had a 98.2906% initial/final error rate. This candidate failed its development
screen and was stopped before the proposed 640-record expansion. No final-speaker
references were used, and no whole-chain text accuracy is claimed for these
research weights. The result covers this transfer and training budget; it does
not measure every possible use of the frozen mesh encoder.

The public raw-video command was also executed on a real 8.48-second query. It
produced 424 posterior frames with 64 labels. Recomputed video-to-posterior values
matched the cached route exactly, including timestamps and decoded tokens. On
the shared CPU environment with one PyTorch thread, the pipeline function took
13.36 seconds and the complete CLI process took 17.14 seconds. This is one
observed run, not a general throughput benchmark.

The trained weights and exact provenance are in `checkpoints/mandarin/mesh/`.
The commands below reproduce the pilot's 100/200-update schedule; higher update
counts remain configurable through the shared trainer.

## Prepare observations

Follow [the existing mesh-speech preparation instructions](mesh-speech.md) to
obtain the pinned upstream source, `mesh_backbone.pt`, and `flame_geometry.pt`.
Their hashes must match the English source readout. Follow the
[Mandarin input contract](mandarin.md) for source, personal reading and query
manifests. Each row retains its genuine SMIRK motion under `features`.

Run extraction separately for each partition:

```bash
python scripts/mesh_speech.py extract \
  --manifest source_motion.jsonl --thunder-source upstream/thunder \
  --backbone prepared/mesh_backbone.pt --geometry prepared/flame_geometry.pt \
  --output work/mesh-source
```

The output manifest adds `mesh_features` while preserving the original motion
path. Apply the same command to the frozen personal reading plan and the query
manifest, writing `work/mesh-personal` and `work/mesh-query`. Extraction does not
read transcripts or audio. Query prediction does not read any transcript, audio,
or alignment fields retained by an external manifest.

## Transfer, train and calibrate

```bash
python scripts/mandarin_mesh.py --threads 1 initialize \
  --english-checkpoint checkpoints/mesh_speech_tfhp_source.pt \
  --manifest work/mesh-source/manifest.jsonl \
  --output work/mandarin-transfer --unit initial_final --seed 6143

python scripts/mandarin.py --threads 1 train \
  --manifest work/mesh-source/manifest.jsonl \
  --initialize work/mandarin-transfer/checkpoint.pt \
  --output work/mandarin-mesh-source --unit initial_final \
  --steps 100 --batch-size 8 --lr 0.001 --seed 6143

python scripts/mandarin.py --threads 1 train \
  --manifest work/mesh-personal/manifest.jsonl \
  --base work/mandarin-mesh-source/checkpoint.pt \
  --output work/mandarin-mesh-personal --unit initial_final \
  --steps 200 --batch-size 8 --lr 0.001 --seed 6143 \
  --budget-seconds 300 --prompt-overhead-seconds 1

python scripts/mandarin.py --threads 1 predict \
  --manifest work/mesh-query/manifest.jsonl \
  --checkpoint work/mandarin-mesh-personal/checkpoint.pt \
  --output work/mandarin-mesh-predictions --beam 64 --top-n 8
```

The training loop checks the mesh encoder, FLAME asset and originating SMIRK
identity. Each cache must also match the hash of its source motion. The English
temporal weights are explicitly transferred across the language and reconstruction
domain; ordinary source continuation and personal calibration require exact
observation-identity agreement.

## Recognize one video

```bash
python scripts/mandarin_mesh.py --threads 1 predict \
  --video recording.mp4 --sample-id recording \
  --checkpoint work/mandarin-mesh-personal/checkpoint.pt \
  --smirk-checkpoint assets/SMIRK_em1.pt \
  --landmarks assets/face_landmarker.task \
  --thunder-source upstream/thunder \
  --backbone prepared/mesh_backbone.pt --geometry prepared/flame_geometry.pt \
  --output work/mandarin-video
```

This public entry point reconstructs the face, derives mesh-speech observations,
and produces the shared Mandarin posterior and blind phonetic-candidate format.
`run.json` records the video and model hashes, observed duration and elapsed time.
It processes a complete recording: both the frozen encoder and the bidirectional
readout use future frames. It does not claim a causal streaming latency.

The prepared upstream weights and research recordings remain external assets.
Only the project's own small trained readouts and their provenance are delivered.
See [ADR 0026](adr/0026-transfer-a-frozen-3d-speech-prior-to-mandarin.md) for the
reason for this transfer experiment and its domain assumptions.
