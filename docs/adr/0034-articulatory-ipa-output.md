# 0034: Compose IPA emissions in identifiable phonological coordinates

## Decision

The `articulatory` candidate uses the existing temporal encoder and CTC training
contract. Its output head scores IPA segments through a fixed PanPhon codebook.
It has no independent segment classifier that can bypass the named feature
coordinates. Blank probability is modeled separately from the conditional
distribution over nonblank segments.

## Why

The engineering objective is useful new-sentence recognition after a few minutes
of personal reading. A scalar error rate does not show which learned
distinctions fail to transfer. Sharing output parameters between related IPA
segments provides a concrete hypothesis for transferring scarce calibration
evidence, while exposing small, named interventions whose effects can be
measured on held-out sentences. This is a candidate, not an assumption that
feature sharing will improve recognition.

[PanPhon](https://aclanthology.org/C16-1328/) supplies phonological features with
defined IPA meanings. [Allophant](https://www.isca-archive.org/interspeech_2023/glocker23_interspeech.html)
shows a related compositional approach in audio recognition; it also uses
individually supervised attribute classifiers. This project does not have
independent video-derived articulator labels, so it does not claim to reproduce
that supervision or its results.

The current 42-segment inventory has 19 varying PanPhon features. Expanding each
feature into indicators for its nonreference values gives 25 columns. After
removing a common segment score, these columns have rank 21. Learning all 25
would introduce four directions that cannot be recovered from segment odds.
The construction retains independent columns in the library's fixed feature
order. It preserves the additive score family while selecting one explicit
coordinate convention. Constant and dependent states remain visible in the
inventory report instead of receiving meaningless trainable rows.

Blank must not compete directly with a sum of many feature log probabilities:
the number of factors would then change the initial blank prior. A separate
Bernoulli probability avoids that artifact while giving CTC the same joint
probability interface used by the existing recognizers.

## Interpretation and limits

For fixed codebook and hidden state, a phone-pair log-odds difference decomposes
exactly into named output coordinates. Editing one coordinate changes specified
head weight rows, and can be evaluated through the unchanged public prediction
and scoring commands. The fixed independent columns remove output-coordinate
nonidentifiability. They do not remove neural hidden-state symmetries, identify
unique training causes, or turn a visual prediction into a measurement of the
tongue or larynx. CTC sequence probabilities also marginalize temporal
alignments, so a frame-level decomposition is not itself a sequence-level causal
explanation.

An actual development confusion exposed a further resource limitation:
PanPhon 0.22.2 distinguishes `/a/` and `/ɑ/` only by `delrel=-1` versus
`delrel=0`, while both carry `back=+1`. That encoding cannot support an anatomical
claim about delayed release causing a vowel substitution. Unspecified (`0`)
states are retained as categories, not treated as a midpoint or silently
equated with negative states. This candidate therefore identifies **codebook
score coordinates**; interventions given an articulatory interpretation must
also inspect the actual phone contrast, such as the `sg` difference between
`/p/` and `/pʰ/`.

This head restricts the segment score family. If that restriction damages
post-calibration recognition, the unrestricted head remains an empirical
control. Acceptance uses new-sentence IPA errors and final blind text errors;
lower CTC loss or an exact decomposition alone does not satisfy the product
goal.
