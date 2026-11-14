# 0042 — Reuse pretrained geometry and motion during personal IPA adaptation

## Status

Experimental comparisons, evaluated with 177.64 seconds of personal reading and
20 different sentences. The framewise model's sequence NLL per phone is
3.079329; the local Conformer's is 3.203585 after the same 64 source tasks.
The richer local representation is therefore not selected over the framewise
one. Neither improves the existing model's greedy phone error rate, so the
sequence-probability improvement is not presented as a text-recognition gain.
The source-fitted affine approximation gives NLL 3.096620 and greedy phone
error 78.4368% when used for both the personal reading and query recordings.
It provides the personal workflow without the external THUNDER weights.

## Decision and reason

The available Mandarin base was learned from eight speakers. Changing the
number of personal parameters and their update multipliers left substantial
errors on a new speaker. Reuse the published TFHP mesh-to-speech encoder to
change the representation on which the short personal update operates.

Keep the original 53 FLAME coordinates and append 512 frozen features. Expand
the existing input projection with zero columns, moving its difference columns
to the corresponding positions. This preserves the original initial function
while source tasks learn to use the additional representation. Reuse the
support/query training and 32-step personal update from ADR 0039.

The first candidate uses only the published input MLP. Its output is computed
from one canonical 3D mouth mesh, so that component adds no temporal context.
It improves the current development sequence probability slightly. However,
an affine function of the original coordinates explains 99.786% of its variance
on source recordings excluded from that fit. Replacing its query features by a
source-fitted affine approximation changes the adapted model's NLL per phone
by only about 0.0012 in that query-only intervention. A separate run also uses
the mapping during the 32-step personal update; its result is reported above.
The mapping can be absorbed into the first linear layer. The retained benefit
therefore concerns initialization and parameter updates, and does not require
an indispensable nonlinear feature at deployment.

The second candidate uses the released Conformer within independent windows of
16 real frames at 25 Hz. Keep the central eight frames from each window. The
encoder's 50 Hz latent positions are averaged in pairs to return one vector per
observed frame. This reuses learned movement patterns without allowing the
pretrained encoder to examine an entire recording. A direct personal update
overfits these new features, so the decisive comparison also trains the base
on different source sentences after the same short personal update.

The 0.64-second bound applies to the pretrained encoder. The existing Mandarin
temporal model still processes its own context. Its CTC posteriors are learned
from natural reading data and are not certified as uniform-prior visual
likelihoods. The released speech-unit classifier, mel-spectrogram predictor,
vocoder and any text decoder are excluded.

## Consequences

Calibration and prediction require only the existing 3D observations once the
known reading has been converted to IPA. The personal reading budget remains
180 seconds, including one second to present each recording. The external
encoder is fixed; source training optimizes the effect of the personal update
on different sentences.

A deterministic representation cannot add new observations. This comparison
tests transfer and sample efficiency. It does not establish the project's
whole-chain 5% text-error target. Both feature variants remain explicit
experimental choices, with separate trained checkpoints and measurements.

## References

- Daněček et al., [Supervising 3D Talking Head Avatars with
  Analysis-by-Audio-Synthesis](https://arxiv.org/abs/2504.13386), 2026 version.
- [Official THUNDER implementation](https://github.com/radekd91/thunder),
  revision `c5605dabe2e7c7e7dd1537e2fa166838522bbe3b`.
- [Published mesh-to-speech models](https://github.com/radekd91/thunder/blob/main/apps/Mesh2Speech/MODEL_ZOO.md).
