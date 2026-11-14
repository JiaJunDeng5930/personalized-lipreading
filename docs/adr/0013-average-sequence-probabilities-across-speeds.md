# ADR 0013: Average sequence probabilities across speaking speeds

## Decision

Offer `--speed-ensemble` for phoneme inference, using the same recognizer at
speeds 1.0, 0.9 and 1.1. Extract the video motion once. The recognizer uses the
same temporal resampling primitive as training augmentation. No additional
calibration recordings, vocabulary, language model or model weights are used.

For each retained phone sequence, compute its exact CTC probability separately
in each view, then take the arithmetic mean of these probabilities. Build the
candidate set from the union of each view's beam candidates. The reported
candidate mass is the sum of the resulting sequence probabilities; normalized
candidate weights are conditional on that retained set.

## Why

The model already trains with ten percent speed variation, yet a single query
speed need not give its best inference. On both development speakers, the
fixed three-speed mixture reduced phone errors after contextual calibration.
The paired experiment also compares with single-speed beam decoding so that
the gain is not attributed merely to changing from greedy to beam search.

CTC emission peaks move with input duration and recurrent context. Averaging
frame probabilities would assume an alignment that the model does not provide.
Complete phone sequences have the same meaning in all views, and an arithmetic
mixture remains a normalized distribution over those sequences. Geometric
averaging was weaker in the aggregate and would require an unavailable
sequence-space normalization constant, so it is not retained.

Profiling the real three-view workload identified per-candidate Python alignment loops as the dominant recognition cost. Exact alignment sums now use batched PyTorch CTCLoss in double precision, removing the handwritten dynamic program. The native operator already computes the required sum over legal alignments:
https://docs.pytorch.org/docs/2.10/generated/torch.nn.CTCLoss.html.

The existing CTC sequence scorer owns mixture scoring too. Language-model
candidate rescoring therefore uses the same exported posterior that generated
the request. Mixture exports keep all component logits and probabilities with
their separate frame clocks; they do not expose a misleading single combined
frame matrix. The optional lexicon decoder requires one clock and is excluded
from this mode by the public CLI grammar.

## Evidence and limits

Development queries and source hashes are recorded in the release evidence,
not copied into implementation constants. The candidate union is still a beam
approximation: omitted sequences may contain substantial probability mass.
Mixture confidence is model probability, not a measured probability of being
correct. The added cost is three small recognizer passes; the video encoder is
unchanged. The final criterion remains held-out video-to-text WER.

CTC's sequence-level marginalization follows Graves et al., ICML 2006:
https://www.cs.toronto.edu/~graves/icml_2006.pdf.
The visual phoneme-to-word decomposition is also used in Shillingford et al.,
Interspeech 2019: https://www.isca-archive.org/interspeech_2019/shillingford19_interspeech.pdf.
The speed-mixture experiment here is an engineering choice, not a claimed
result from either paper.
