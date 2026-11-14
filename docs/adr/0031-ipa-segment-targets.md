# 0031 — Predict IPA segments without a spelling or syllable decoder

## Decision and reason

Use International Phonetic Alphabet segments as the new recognition target.
The user's intermediate representation describes speech sounds and their
uncertainty. The earlier Mandarin initial/final and whole-syllable experiments
bound this interface to Pinyin categories and a legal-syllable search. That
choice also introduced observed search insertions on an otherwise fitted model.

Reuse pinned Dragon Mapper 0.3.0 for dictionary transcription and pypinyin 0.55.0
for whole-phrase readings. Pinyin remains an internal lookup key. Neither the
model classes nor its exported language-decoder candidates contain that key.
The symbol inventory is derived from the packaged pronunciation resource before
any training or evaluation text is read.

An affricate and its aspiration form one segment, for example `t͡ɕʰ`; vowel
transitions are successive segments. The existing lexicon-free CTC decoder
retains its greedy candidate and recomputes sequence probabilities. It has no
Chinese syllable or text constraint. Unknown dictionary readings remain errors.

These labels follow one broad dictionary transcription convention. They are not
narrow acoustic measurements of a user's articulation. The current data path
provides Mandarin labels, using symbols whose phonetic meanings are shared
across languages; this does not claim training on every language. Tone and
syllable boundaries are not emitted by the segment model. A future tonal model
needs appropriate supervision and a measured contribution to the same text goal.

The public training, label, pronunciation scoring and reading-selection commands
default to IPA. Earlier explicit unit options remain to reproduce and diagnose
the already measured failures. Their metrics do not become comparable to IPA
phone error merely by renaming them.

## References

- [International Phonetic Association chart](https://www.internationalphoneticassociation.org/IPAcharts/IPA_charts_TI/IPA_charts_TI.html)
- [Dragon Mapper API](https://tsroten.github.io/dragonmapper/api.html)
- [Dragon Mapper implementation](https://github.com/tsroten/dragonmapper)
