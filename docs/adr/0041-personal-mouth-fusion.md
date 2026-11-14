# 0041 — Add independent mouth measurements without relearning the base

## Reason

Personal updates to the existing 53 FLAME motion coordinates did not provide
enough information to recognize a new speaker's IPA. An independently fitted
mouth contour can retain movement that the whole-face parameterization loses.
SPECTRE's reconstruction work also motivates checking preservation of visible
speech separately from geometric fitting accuracy [1]. This motivates a measured
input change; it does not establish that another landmark extractor will improve
recognition.

The available paired source observations cover 64 recordings from eight people,
with 380.20 seconds of video. The existing base used 297 source recordings.
Updating all shared weights on the small paired subset made the new person's
sequence loss worse. We therefore keep those weights fixed during source
training and learn only the connections from the additional observations.

Those connections start at zero. The original projection's position and
difference columns retain their meanings when its input is extended. Source
tasks still evaluate different sentences after the personal update, following
the adaptation objective used for speaker-code meta-learning [2]. The personal
update retains all visual weights, so the limited paired source set does not
constrain a new person to a few population directions.

## Decision and scope

Reuse the existing sequence calibration and prediction code. Compare the
existing twelve mouth measurements with the full measured 3D mouth contour.
The latter comparison checks whether choosing distances discarded useful
directions or local changes. Both observations use the original video clock.

The same 177.64-second personal reading set and 20 different query recordings
are used for the development comparison. The best measured fusion checkpoint
so far has sequence negative log likelihood 3.1611 per reference IPA and greedy
IPA error 76.87%. It has not improved the previous best checkpoint or met the
5% whole-chain text-error objective. This route remains experimental.

The exported values retain the complete CTC posterior. They inherit the base's
learned statistical associations and are not presented as visual likelihoods
under uniform phoneme priors. Query prediction reads motion only. It does not
read query text, audio, or phone timing.

## Running the comparison

Use the known-reading manifest format described in
[personal sequence learning](../personal-sequence.md). `mouth-root` contains
`<recording-id>.npz` files produced by the existing
`scripts/mouth_geometry_model.py extract` command. The files contain
head-normalized 3D lip and chin coordinates, landmark indices, and timestamps.

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1

python scripts/learn_personal_mouth_fusion.py prepare \
  --manifest source.jsonl --mouth-root mouth_motion \
  --available-only --output prepared/fused_source.pt
python scripts/learn_personal_mouth_fusion.py prepare \
  --manifest calibration.jsonl --mouth-root mouth_motion \
  --output prepared/fused_calibration.pt
python scripts/learn_personal_mouth_fusion.py train \
  --prepared prepared/fused_source.pt \
  --initialize checkpoints/ipa/aligned/whole_plus_local_meta.pt \
  --output runs/mouth_fusion --tasks 64
python scripts/learn_personal_mouth_fusion.py adapt \
  --prepared prepared/fused_calibration.pt \
  --checkpoint runs/mouth_fusion/checkpoint.pt \
  --output runs/mouth_person --steps 32
python scripts/learn_personal_mouth_fusion.py predict \
  --manifest query.jsonl --mouth-root mouth_motion \
  --checkpoint runs/mouth_person/checkpoint.pt --output runs/mouth_predictions
python scripts/learn_personal_mouth_fusion.py evaluate \
  --prediction-directory runs/mouth_predictions \
  --references query_references.jsonl --output runs/mouth_score.json
```

`--available-only` explicitly selects the paired source subset and reports its
actual size. Personal preparation requires all selected recordings. Source
training changes only the new input connections; `--tasks 0` creates the zero
extension used for the direct-personal-calibration comparison. To use all mouth
points, pass `--representation landmarks` to both preparation commands. The
checkpoint records the representation used by prediction.

## References

1. Filntisis et al., *SPECTRE: Visual Speech-Aware Perceptual 3D Facial Expression
   Reconstruction from Videos*, CVPR Workshops 2023.
   https://filby89.github.io/spectre/
2. Wu et al., *Speaker Code Based Speaker Adaptive Training Using Model Agnostic
   Meta-Learning*, Interspeech 2020.
   https://www.isca-archive.org/interspeech_2020/wu20o_interspeech.pdf
