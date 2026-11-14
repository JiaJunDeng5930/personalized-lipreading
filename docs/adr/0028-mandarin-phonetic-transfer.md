# 0028 — Preserve a learned articulation head across a language change

## Decision

Add one explicitly approximate Mandarin-to-ARPABET transfer inventory and keep
the existing English mesh readout, including its output layer. A new speaker's
reading defines the personal mean and scale before optional gradient updates.
The same public Mandarin training and prediction operations remain responsible
for reading budgets, observations, and sequence probabilities.

## Reason

The measured Mandarin runs with randomly initialized pronunciation heads
produced mostly deletions and incorrect syllables after a five-minute personal
reading. More long-sentence CTC updates were expensive and did not establish a
useful emission model. The existing English head already learned emission and
articulation behavior. Reusing that behavior tests a different mechanism from
transferring only its hidden layers.

Chinese initials and finals are not uniformly single English phonemes. A complex
final therefore maps to a sequence of transfer symbols, rather than an average
of several output-layer weights. Some Mandarin contrasts have no English symbol.
They remain explicit ambiguities. A decoder groups aliases before beam search
and counts each retained code sequence once when computing probability mass.
It exports spelling groups and alternative syllable segmentations to the final
language decoder. Choosing a display spelling is not a recognition decision.

The English source trainer normalized each speaker independently. Its stored
pooled statistics do not describe the coordinates used by every training item.
For this experiment, directly use statistics of the new person's permitted
reading, rather than analytically preserving a pooled-coordinate function.
Initialization records and charges those readings. Later personal updates must
use that same set; otherwise the reported reading budget would omit data already
used to define the coordinate system.

## Scope and consequences

The mapping is a research hypothesis, not an IPA transcription standard or an
assertion that Mandarin and English sounds are identical. Tone is not observed.
The corpus-wide inventory is fixed independently of query text. Queries still
use only identified three-dimensional observations. The English temporal head
was trained on GRID; that narrower source is distinct from the larger frozen
THUNDER encoder's pretraining.

The comparison first evaluates personal normalization with zero gradient
updates, then a bounded 200-update personal adaptation. New development
sentences, rather than fitting the permitted reading, determine whether further
training is justified. Actual results belong to release evidence, not a duplicate
architecture description here.

A final matched-context comparison addresses the source head's short-recording
training distribution. It composes adjacent true calibration alignment spans into
approximately two-second windows and uses overlapping readout context at query
time. This differs from training on isolated syllables and then asking the same
recurrent network to process an arbitrarily long sentence. The experiment retains
all original recording charges and stops after the same 200 personal updates.

## References

- [Yang, Zhang and Yan, Acoustic units selection in Chinese-English bilingual speech recognition](https://www.isca-archive.org/nolisp_2007/yang07_nolisp.html):
  contrasts linguistic and learned cross-language inventory sharing.
- [Glocker, Herygers and Georges, Allophant](https://www.isca-archive.org/interspeech_2023/glocker23_interspeech.html):
  motivates articulatory attributes for cross-language recognition; its learned
  multilingual model is not implemented or claimed here.
- [Yang et al., LTA-L2S](https://arxiv.org/abs/2509.25670):
  studies English-to-Mandarin audiovisual transfer; it does not establish this
  project's motion-only accuracy or its five-minute calibration result.
