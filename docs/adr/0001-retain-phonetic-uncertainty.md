# ADR 0001: retain phonetic uncertainty between 3D motion and text

## Decision and reasons

Visual mouth movement can support several plausible sound sequences. Sending
only one hard-decoded sequence to a language model discards alternatives before
the language model can use context. Retain complete frame probabilities and
multiple whole-sequence hypotheses at that boundary.

CTC leaves phoneme count, timing, and repeated sounds unresolved. A blank is a
CTC alignment symbol, not a phoneme or a silence label. Summaries over a retained
set of candidates must identify their conditional meaning and the probability
mass omitted by the search. An individual position's high conditional weight
does not justify deleting other sequences or treating positions as independent.

The language model contributes ordinary text proposals. Recomputing a proposal's
phonetic probability against the original posterior gives a useful comparison,
but does not supply the language model's missing sequence likelihood. It is
therefore a separately measured selection policy, not a claim of optimal
probabilistic fusion. Keep raw LLM choice and phonetic reranking distinguishable.

Pronunciation targets come from a dictionary, rather than measured acoustic
phonemes. The GRID profile treats isolated letters as letter names; ordinary
English needs the English profile so that an article is not forced to a letter
name. This distinction belongs in checkpoint provenance and in the interpretation
of phoneme error rate.

GRID filenames encode the spoken sentence. Inference requests therefore use
opaque identifiers and a whitelist of phonetic fields. Reference text, word
boundaries, filenames, and paths stay outside the language-model request. Missing
or failed recordings remain in the full word-error denominator.

## References

- [CTC loss and its alignment model](https://docs.pytorch.org/docs/2.10/generated/torch.nn.CTCLoss.html)
- [CMU pronunciation dictionary](https://github.com/cmusphinx/cmudict)
- [VALLR](https://openaccess.thecvf.com/content/ICCV2025/html/Thomas_VALLR_Visual_ASR_Language_Model_for_Lip_Reading_ICCV_2025_paper.html)
