# 0037: Calibrate visible gestures across IPA segments

Status: experimental; does not replace the existing IPA recognizer.

## Reason for the change

A new user should learn to use the system after a few minutes of reading.
Independent personal parameters for each phoneme need examples of many
combinations. Visible lip contact and rounding recur across phonemes, so their
personal corrections can share observations. Sustaining a gesture across
adjacent IPA segments also provides no evidence for an extra visual boundary.

The implementation estimates one personal vector shared by both visible
gestures. Source training updates the base on different sentences after the
short personal update. The source data never provide a phone-transition or
word-frequency model to inference.

## Changes prompted by the first implementations

Training solely on collapsed gesture strings lost essential timing
information: a binary stream then specifies little more than alternation
count. That model could lower its loss while predicting nearly constant
streams. The retained training objective instead integrates supervision over
nearby frames around training-only audio timing estimates. The width expresses
timing uncertainty; equal successive gesture instructions do not require a
new boundary.

An initial third stream assigned vowel height categories to lip opening.
Whole-sentence holdouts gave AUC values near chance for that stream, while
contact and rounding had reproducible information. Vowel height describes a
different aspect of articulation from measured lip aperture. The proxy stream
was removed, rather than treating it as an obligatory part of the model.

IPA candidates with the same specified visible gestures retain the same
visual scores. Unspecified tongue or laryngeal distinctions do not acquire
hand-assigned preferences. Candidate scores average over a declared uniform
duration reference, so the number of admissible alignments alone does not
reward a candidate. Independent gesture timing is an approximation and does
not recover all relations between different gestures.

## Practical limit

The two gestures alone do not identify all IPA segments or visually silent
phone boundaries. The frame distributions and the candidate-scoring command
preserve that ambiguity. The event display uses the user's measured mean
phone rate, which does not recover precise boundaries in an unseen sentence.
The complete unknown-sentence IPA result remains the criterion for replacing
the existing recognizer; improved support fit is insufficient.

## Sources considered

- Saenko, Darrell, and Glass, *Articulatory Features for Robust Visual Speech
  Recognition* (ICMI 2004):
  https://sls.csail.mit.edu/publications/2004/saenko_icmi_04.pdf
- Kim, Hwang, and Kim, *Seeing Speech: Learning Visible Articulatory Dynamics
  for Speech-Driven 3D Facial Animation* (NeurIPS 2026):
  https://irislab.cau.ac.kr/NeurIPS2026-SeeingSpeech/

The second work supplies useful definitions of surface motion, not evidence
of phoneme recognition accuracy.
