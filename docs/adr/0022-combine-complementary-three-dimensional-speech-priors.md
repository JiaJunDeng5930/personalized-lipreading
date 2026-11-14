# Combine complementary three-dimensional speech priors at sequence level

## Decision and reason

Keep the compact, personally calibrated FLAME recognizer and the source-trained
THUNDER and speech-synchronized perceptual mesh recognizers as separate conditional
distributions. Combine one native-speed distribution from each with equal probability.
All consume genuine reconstructed
geometry from the same camera recording and use the same personal readings. The
combination requires no additional recording, query label, learned gate, or language
model training.

The larger mesh prior improved both development speakers after source mapping, but
did not make all the older recognizer's decisions redundant. A fixed equal-mixture
probe improved both speakers again. This is evidence for combining these two learned
priors rather than replacing the previous recognizer entirely. The speech-synchronized
mesh readout was worse by itself, but one predefined three-way equal mixture improved
both development people again. Retain it as a complementary component, without
additional weight search. Detailed counts and
predictions belong to the run evidence; the final text objective still requires an
independent blind language-model evaluation.

CTC recognizers can place peaks at different times even when their inputs share the
same physical clock. These recognizers also emit at different frame rates. Averaging frames
would introduce an unmeasured alignment assumption. Reuse the existing arithmetic
mixture of complete CTC sequence probabilities instead: propose candidates from
each model, score each proposed sequence under both full distributions, and average
those probabilities. Candidate truncation remains explicit and is not an exhaustive
search guarantee.

Use one original-speed view per model so the older recognizer's three speed views
do not implicitly receive three times the weight. Uniform weights remain the only
supported mixture. The archive reader identifies a mixture by its weights, not by
the presence of speed-specific metadata, because speed and model are now two uses
of the same probability operation.

## Consequences

The public combiner requires identical query IDs and compatible phoneme columns.
An explicitly failed source prediction stays failed in the combined batch; silently
using whichever model succeeded would change this fixed recipe. Private dataset IDs
remain in the scoring map and predictions, while the language model receives opaque
IDs and phoneme evidence. Each source posterior hash remains recorded.

This adds the two mesh encoders' inference cost. It does not require an extra camera
pass: the original SPECTRE result and the small personal expression-head adjustment
share the cached video encoder outputs. This is an utterance-level inference recipe,
not a streaming latency guarantee.

## Basis

- Existing sequence-probability implementation and independent public acceptance in
  ADR 0013 are reused; the probability definition is unchanged.
- [THUNDER](https://github.com/radekd91/thunder) supplies the pretrained geometry prior.
- [Speech-mesh representation](https://github.com/kaist-ami/Perceptual-3D-Talking-Head)
  supplies the complementary geometry prior.
- [PyTorch CTC loss](https://docs.pytorch.org/docs/2.10/generated/torch.nn.CTCLoss.html)
  supplies the native complete-sequence scoring operator.
