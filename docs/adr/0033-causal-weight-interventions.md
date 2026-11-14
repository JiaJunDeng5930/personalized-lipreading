# 0033 — Separate weight interventions from pronunciation accuracy

## Decision and evidence

Use the existing temporal model's named modules, PyTorch forward hooks and
checkpoint tensors for diagnosis. The measured failure already has a useful
controlled pair: the 200-update and 1,000-update personal checkpoints have the
same architecture, output units and reading set. No transformer-specific tool
or separately trained sparse autoencoder is needed for this first question.

Apply the recipient's input statistics to both models. Otherwise an apparent
weight effect can actually be a change in observation coordinates. Compare
same-input parameter restoration with same-input activation replacement. The
donor is a real model in the same training lineage, not a reference-derived
oracle activation.

The observed discrepancy is that later personal learning decreases calibration
CTC loss while increasing query CTC loss, without appreciably changing query
edit counts. A path integral of weight gradients localizes most of this increase
to the last two temporal blocks and the output layer. Directly scaling the final
affine weights and bias confirms that confidence can change substantially while
the greedy recognition errors remain unchanged. Loss reduction alone therefore
cannot establish progress toward the engineering accuracy target.

A separate temporal-kernel edit produces small reductions in both discovery and
confirmation errors, but still fails the accuracy goal. Keep the actual edited
checkpoints and all outputs rather than describing a candidate edit as a proven
solution. The diagnostic uses ten development reference sentences to choose its
edits; it is not a personal learning procedure restricted to five minutes of
reading. The other ten development sentences confirm only this local experiment
and are not a new project-wide final test set.

## Why the measurements are separate

CTC loss, greedy phonetic edits and syllable beam edits respond to different
changes. A positive logit rescaling leaves greedy argmax unchanged but changes
alignment sums and beam results. Reporting these together makes this distinction
visible. A gradient path decomposition is mathematically path-dependent;
parameter and activation interchanges measure their own specified
counterfactuals and do not identify a unique causal explanation.

## References

- [Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/):
  use a concrete observed behavior to motivate a specific weight intervention.
- [How to use and interpret activation patching](https://arxiv.org/html/2404.15255v1):
  distinguish exploratory sweeps, confirmatory experiments and the chosen metric.
- [Integrated Gradients](https://proceedings.mlr.press/v70/sundararajan17a.html):
  path integration of derivatives; here the integration variables are model
  parameters rather than input coordinates.
