# Diagnosing changes in temporal pronunciation weights

This command investigates the already-trained temporal Mandarin checkpoints.
Those historical checkpoints predict Mandarin initials/finals, not universal IPA
phones. The diagnostic does not change their target semantics. Its purpose is to
connect an observed failure with a reproducible intervention on a named part of
the computation.

## Compare computations on the same observations

```bash
PYTHONPATH=src python scripts/diagnose_weights.py --threads 1 compare \
  --recipient checkpoints/mandarin/temporal/personal175_1000.pt \
  --donor checkpoints/mandarin/temporal/personal175_200.pt \
  --manifest discovery_motion.jsonl --references discovery_references.jsonl \
  --output work/interchange.json
```

The observation manifest uses the existing identified motion format. References
contain exactly one `{ "id": "...", "text": "..." }` row per recording. They
are evaluation inputs to this diagnostic command. They are not provided to the
ordinary prediction command.

Both networks receive identical tensors computed with the recipient's recorded
normalization statistics. The comparison includes both complete networks,
restoration of each parameter group from the donor, and replacement of each
intermediate activation with the donor activation on the same video. A donor
network is not assumed to be correct. The output records greedy edit counts,
CTC negative log-likelihood per reference unit, blank probabilities, entropy,
activation norms and individual recording results.

Parameter restoration and activation replacement answer different questions.
Restoring one block changes that block's function on the recipient's current
input. Replacing its output also replaces the effects of all preceding donor
blocks. Neither experiment by itself identifies a unique circuit.

## Attribute a measured loss change to a specified parameter path

```bash
PYTHONPATH=src python scripts/diagnose_weights.py --threads 1 attribute \
  --recipient checkpoints/mandarin/temporal/personal175_1000.pt \
  --donor checkpoints/mandarin/temporal/personal175_200.pt \
  --manifest discovery_motion.jsonl --references discovery_references.jsonl \
  --steps 12 --output work/weight-path.json
```

This integrates the gradient of reference CTC loss along the straight line from
the donor weights to the recipient weights. It reports each module's
contribution, the observed loss difference and the numerical integration
residual. The decomposition depends on this path. Actual parameter interchanges
are reported separately, so a gradient estimate is not described as an observed
intervention effect.

## Export an explicit weight edit

A plan names every modified parameter and records the reason:

```json
{
  "reason": "Test whether excessive output confidence explains the loss increase",
  "operations": [
    {
      "kind": "scale",
      "parameters": ["head.1.weight", "head.1.bias"],
      "factor": 0.3333333333333333
    }
  ]
}
```

```bash
PYTHONPATH=src python scripts/diagnose_weights.py edit \
  --checkpoint checkpoints/mandarin/temporal/personal175_1000.pt \
  --plan edit.json --output work/temperature3

PYTHONPATH=src python scripts/mandarin.py --threads 1 predict \
  --manifest query_motion.jsonl --checkpoint work/temperature3/checkpoint.pt \
  --output work/temperature3/prediction
```

The edit command writes an ordinary prediction-compatible checkpoint and a
receipt containing the original/donor hashes and the number of changed scalar
weights. It keeps the baseline file and normalization statistics unchanged.
`scale` multiplies whole named tensors. `scale_conv_neighbors` multiplies the
left and right taps of named three-tap temporal convolution tensors. `restore`
copies the named tensors from an explicitly supplied compatible donor.

Editing uses direct tensor assignments, without an optimizer. The separate
attribution command uses gradients for diagnosis. For a final affine layer,
scaling all weights and biases by the same positive value preserves the exact
real-arithmetic argmax while changing softmax confidence. CTC sequence ranking
and finite beam search can still change. Report both loss and recognition errors.

The measured edits and their internal discovery/confirmation split are described
in [the checkpoint evidence](../checkpoints/mandarin/weight_edits/README.md).
