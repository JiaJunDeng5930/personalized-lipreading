# 0040: Preserve phone uncertainty across CTC paths

## Reason

A CTC blank is an alignment choice. When probability is spread across several
IPA labels, blank can be the largest individual label even though most path
probability describes another phone. Choosing one path before the language
stage can therefore remove the uncertain events that the user wants to keep.

On the existing 177.64-second personal model, the 20 development recordings
produce 1,398 greedy phones. The complete path distribution expects 2,533.01;
the reference contains 2,546. The absolute count error still averages 9.20
phones per recording. Agreement of aggregate counts does not establish phone
identity or text accuracy.

## Decision

Expose the complete output-length distribution and conditional IPA marginals
at each output position. Infer the default length from the model distribution;
an explicitly requested length is a hypothesis, not an observed phone count.
Retain the original frame probabilities for scoring complete language-stage
candidates. Do not add a language model or change the neural posterior's priors.

The recurrence tracks output count and previous frame label. This sums all CTC
paths without a transcript, a beam, or a greedy alignment. An independent
black-box CLI test enumerates short frame paths to check the external result.

## Consequences

Position marginals are dependent. Their product is not a sentence probability,
and their individual modes are not a joint MAP prediction. On the same 20
development recordings, the modes have 90.22% PER: restoring the number of
events alone does not repair their identities. Downstream decoding must use
the distributions and be evaluated separately.

The implementation targets short recordings. Its exact forward table costs
quadratic space in the number of frames. Continuous video needs bounded
utterances or another streaming representation; this change does not claim
streaming inference.

Related work: [Mangu, Brill, and Stolcke (2000)](https://arxiv.org/abs/cs/0010012)
explains why MAP strings and minimum word error need not agree and develops
confusion networks. This implementation uses exact CTC position marginals;
it does not claim to reproduce that paper's word-lattice algorithm or to
minimize edit distance.
