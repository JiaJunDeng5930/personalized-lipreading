# 0029 — Measure the reconstruction domain before discarding a speech prior

## Decision and reason

Compare the official SPECTRE reconstruction with the measured SMIRK transfer on
the same Mandarin speaker and reading plan. SPECTRE was trained with a visual
speech perception objective, and the project's English temporal readout was
trained on its coefficients. Switching to SMIRK changes the distribution entering
that readout even though both reconstruct FLAME expression and jaw movement.
The poor measured Mandarin transfer therefore does not isolate a language problem.

Keep the frozen TFHP mesh encoder, English articulation head, approximate Mandarin
transfer inventory, personal normalization, 200-update schedule and query sentences
fixed. This tests whether restoring the learned geometric domain improves the
complete video-to-pronunciation route. It is a bounded development experiment,
not a new claim that one reconstruction method is universally better.

## Consequences

The original SPECTRE crop, temporal reconstruction and provenance remain intact.
The Mandarin identity adapter recognizes its actual `preprocessing_version`
field; it does not relabel a SPECTRE observation as SMIRK. The public video
commands share the existing motion-to-mesh-to-pronunciation composition, while
each reconstruction owns its model lifetime. No second decoder or training loop
is introduced.

All 25 permitted personal readings define the normalization coordinates and are
charged even before gradient updates. Their video plus prompt time is 299.32
seconds. Twenty new development recordings provide the recognition comparison.
Only their RGB frames enter reconstruction and prediction. Final-speaker
references remain outside this experiment.

Use float32 for this comparison. A real 120-frame probe of a faster bfloat16
configuration found expression RMSE 0.04548 and maximum absolute difference
0.17928 relative to the float32 run. The probe also changed batch size and thread
count, so it does not isolate a dtype-only speed effect. Its speed benefit does
not establish preservation of recognition behavior.
Three independent float32 extraction partitions exploit the available CPU budget
without retaining several frozen stages in one process. Cache identity includes
the original weights and preprocessing, so later runs can reuse completed clips.

The evaluation preserves all transfer-code spelling aliases for a subsequent
blind language decoder. First-spelling syllable error is a development diagnostic;
the final engineering target remains Chinese text error over the complete chain.

## References

- [SPECTRE author repository](https://github.com/filby89/spectre): speech-aware
  reconstruction and official pretrained weights.
- [SPECTRE paper](https://arxiv.org/abs/2207.11094): visual speech-aware supervision
  of expressive monocular three-dimensional face reconstruction.
- [ADR 0028](0028-mandarin-phonetic-transfer.md): why the English output head and
  its per-speaker normalization are retained for this comparison.
