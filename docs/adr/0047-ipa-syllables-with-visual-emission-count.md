# 0047 — Predict IPA syllables with a visual emission count

## Status

The experimental implementation uses the video capture and prediction
interface in `scripts/duration_ipa.py`. The current fitted vocabulary is
broad Mandarin IPA without tone.

## Decisions

The same visual encoder supplies two parts of a normalized pronunciation
model. The CTC frame distribution supplies the probability of each total
number of phones. This probability sums all CTC alignments with that number
of nonblank emissions after collapse, including their possible identities.
The syllable decoder reads the observed video features and the IPA syllables
already emitted. Its next-syllable probabilities are normalized over the
syllables that fit the remaining phone count. A path completes when it has
emitted every phone. The probability of a grouped path is its visual count
probability times the conditional probabilities of its syllables.

The decoder checkpoint may assign several output components to a syllable.
Each component reads the same decoder state. The syllable logit is the
log-sum-exp of its component logits. After normalization, its probability
is the sum of the probabilities of its components. This lets one IPA
syllable keep several learned ways of recognizing it. The checkpoint
stores a map from component rows to the IPA inventory, and each syllable
has at least one row. Personalization and inference use the same mapping.

This construction addresses two failures measured on real recordings. A
free end token frequently placed the empty pronunciation above all longer
ones, even on recordings containing speech. Providing an accurate phone
count to the segment-by-segment decoder still left many incorrect phone
identities. Emitting whole syllables improved those identities compared
with the same count and visual states. Merely restricting the CTC outputs
to legal syllables yielded little change.

The model output is a flat IPA sequence. Distinct syllabifications can render
the same sequence, so its probability sums the probabilities of all those
paths. Beam search discovers candidate sequences. The exported candidates
are unique flat IPA, sorted by exact probabilities from all their possible
syllabifications. The prediction includes the probability mass outside the
retained list. The scoring command can compute a sequence that the beam did
not discover using the same posterior and checkpoints.

The count head and the conditional decoder share the visual states.
Personalization updates the cross-attention adapters using the speaker's
known IPA syllables. Each adapter identifies its source weights, speaker
and calibration recordings. Capture and inference preserve the video clock.
Cross-attention reads only available video observations. The visual encoder
can use surrounding observed frames to predict at a missing position. A
video with no usable appearance records a failed query.

## Experimental commands

Capture the known and query videos with the appearance stem identified by
the source visual checkpoint, using `scripts/duration_ipa.py capture`.
Supply a speaker and known Mandarin text or explicit IPA syllables in the
calibration rows. Use disjoint video-only query rows with the same speaker.

```bash
python scripts/duration_ipa.py syllable-adapt \
  --visual visual.pt --decoder decoder.pt --manifest known-observations/manifest.jsonl \
  --output personal.pt
python scripts/duration_ipa.py syllable-predict \
  --visual visual.pt --decoder decoder.pt --personal personal.pt \
  --manifest query-observations/manifest.jsonl --output query-ipa
python scripts/duration_ipa.py syllable-score \
  --visual visual.pt --decoder decoder.pt --personal personal.pt \
  --posterior query-ipa/posteriors/example.npz --units t a
```

The local experiment assets describe which source readout, visual encoder,
stem and trained syllable weights were imported. Predictions export IPA
sequences and probabilities. `text_requests` provides the IPA candidate list
and its omitted mass for separately evaluated text reconstruction.

## Measured development behavior

The normal command fitted 80 personal updates on 17 known readings from
speaker 158 in 10.13 seconds, including encoding already captured observations
and saving the adapter. All 32 disjoint queries succeeded. On the original
20 recordings the model made 780 IPA edits, compared with 774 for the personal
whole-video CTC, over 2,315 reference phones. On 12 further recordings it made
368 and the CTC made 405 over 1,187 phones. Exact recovery of selected
meaning-critical spans changed from 5 to 12 and from 1 to 4.

On speaker 019 with the same visual representation and 21 known readings,
the personal CTC and syllable decoder made 703 and 671 edits over 2,180
reference phones. An earlier personalized whole-video CTC checkpoint made
625 edits on the same queries. The cohorts are development material.

Two recaptured raw videos reproduced their cached first IPA. Rebatching two
held recordings preserved their first IPA and probabilities. Changing the
stored values of unavailable observations left the predictions invariant.
Fully unavailable recordings reported failures. On a small set of 13
acoustically verified phones with strong local visual CTC support, the CTC
unambiguously recovered 12 and the grouped decoder recovered eight.

The frozen experimental predictions, which agreed with 31 of the 32
normal-entry first choices, were read independently and blindly from their
IPA. Compared with the personal CTC they retained the equivalent of 6.25
instead of 2.5 of 64 reference facts, averaging paired reader and judge
votes. Unsupported assertions increased from 1 to 4.75. The development
evidence favors preserving meaningful IPA spans and identifies clear-visual
regressions for further training.

## Development behavior with several output components

With identical video states and correct IPA prefixes on 24 source
validation recordings, projecting several historical output components
into each pronunciation recovered 554 of 1,012 syllables. The single-row
output recovered 499. Replacing the video with a different recording of
the same speaker reduced the counts to 38 and 59. The same two models
recovered 523 and 446 syllables exclusively with the actual video.

Using the same multi-component output during both calibration and
prediction produced 730 edits over 2,315 phones and 347 over 1,187 at
the normal entry point on the two development cohorts from speaker 158.
The whole-video personalized CTC made 774 and 405 edits. Complete
meaning-critical spans changed from 5 to 13 and from 1 to 3. The equivalent
experimental replay agreed on 31 of the 32 first choices after summing
every admissible syllabification. Two missing-observation exercises
preserved the clock and the distribution across alternative stored
payloads. The new decoder recovered 10 of 13 strongly supported,
acoustically verified phones, compared with eight for the previous
syllable decoder and 12 for the CTC.

### Effect of more varied source recordings

Three source fits started from the same component decoder and supervised
57,900 syllables in 720 steps. Two arms use the same recordings, with the
second example in each batch read from either the raw capture or a saved
mouth crop. The third arm replaces the second example with a previously
unused crop of the same syllable count. Changing from the familiar crops
to the novel crops changes first-choice errors from 718 to 683 and from
365 to 357 in the two 158 cohorts. On the separate source validation
set, the corresponding counts are 959 and 988.

After calibration with 17 and 21 known readings, the continued model
makes 672, 319 and 577 edits across the two 158 cohorts and the
independent 019 cohort. The strongest available CTC controls make 774,
405 and 625 edits on the same recordings. The cohorts contain 2,315,
1,187 and 2,180 reference phones. Exact meaning-critical spans change
from 5 to 24, from 1 to 3 and from 4 to 7. The previous component
checkpoint makes 730, 347 and 643 edits and recovers 13, 3 and 9 spans.
All 52 video queries succeed. The continued model recovers 12 of the
13 strong-visual diagnostic phones and preserves the missing-frame and
probability contracts.

In a new blind comparison with the previous component checkpoint,
retained facts average 13.25 and 14.5 out of 116. Unsupported assertions
change from 18 to 14.25, and explicit conflicts from 1.25 to 0.75.
Retained facts increase on 158 and decline on 019. In a verified 019
recording, both occurrences of “住宿” still produce exactly the IPA
for “数据”. A separate recording contains local visual evidence favoring
“住宿”, and the syllable decoder still favors the competing term with
the correct preceding IPA.

A direct blind test compared the continued model with the strongest
available CTC outputs. Eight readers and four independent judges
evaluated first-choice IPA from the same 52 recordings. Average
retention rises from 2.25 to 21.5 of 116 reference facts. The 158
cohorts contribute 1.5 versus 14.5 retained facts and 019 contributes
0.75 versus 7.0. Unsupported assertions rise from 4 to 13, and explicit
conflicts from zero to 3.25. The recovered pronunciation preserves
more original meaning on both speakers and also supports some
repeatable wrong readings.
