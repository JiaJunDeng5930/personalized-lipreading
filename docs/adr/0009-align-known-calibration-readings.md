# Align the known calibration reading before word-segment adaptation

## Decision

The optional `align_calibration.py` command accepts calibration videos with audio
and their displayed text, and returns word intervals in the video time base. It
uses an existing Wav2Vec2 CTC acoustic model and `ctc-segmentation`; it does not
recognize or substitute the transcript. Query and test rows are ignored before
any file is opened. Ordinary motion recognition continues to consume only FLAME
coefficients.

## Reason

Short personal calibration sessions contain known reading text. Word-segment
supervision reduced development phoneme errors compared with sentence-only
adaptation, but the initial experiment used corpus word boundaries. An actual
alignment step is therefore needed to measure that method with obtainable input.

The acoustic model is loaded once per session and remains an optional dependency.
Use `ctc-segmentation` 1.7.5 because its build supports NumPy 2; version 1.7.4
actually failed to import in the tested environment after an isolated build.

For the GRID profile, isolated letters are aligned using spoken spellings such
as `CUE`, while the training label remains `q`. Word boundaries between aligned
character emissions use their midpoint. The library's generic utterance helper
assigned half the initial silence to the first word, which distorted short-word
segments in the development recordings. The CTC path computation itself remains
in the existing library.

## Limits

This step requires audible calibration and the actual reading transcript. A
forced alignment does not verify that the person read every displayed word;
per-word log scores are retained for inspection. Silent calibration can use the
existing sentence-only adaptation path. The bundled configuration is English;
another language requires a matching acoustic model and pronunciation handling.

## Sources

- [ctc-segmentation and its Wav2Vec2 integration](https://github.com/lumaku/ctc-segmentation)
- [Official Wav2Vec2-base-960h model](https://huggingface.co/facebook/wav2vec2-base-960h)
- [PyTorch forced-alignment tutorial](https://docs.pytorch.org/audio/stable/tutorials/forced_alignment_tutorial.html)
