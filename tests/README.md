# Public workflow acceptance

Install the package with `pip install -e .`, then run `python -m pytest -q`.
Tests invoke the documented command-line entry points
in subprocesses. They do not import project implementations or simulate a
recognizer or language model. The supplied trained checkpoint and real derived
motion example are used for inference.

These tests check that inference preserves multiple phoneme hypotheses and
complete frame probabilities; private references and filenames do not enter
language-model requests; unsuccessful inputs do not produce successful text;
and evaluation counts missing or failed outputs in the full corpus WER.
Candidate sequence probabilities are independently recomputed with PyTorch
CTCLoss from the exported probability matrix.
The frozen previous result must reproduce 23 word errors over 108 reference
words. Replaying that result does not evaluate a newly trained model.

To run the video acceptance case, provide the real external assets:

```bash
export LIP3D_TEST_VIDEO=/path/to/clip.mpg
export LIP3D_SPECTRE_CHECKPOINT=/path/to/spectre_model.tar
export LIP3D_LANDMARKS=/path/to/shape_predictor_68_face_landmarks.dat
python -m pytest -q
```

The video test removes the audio track without re-encoding the video, renames
the clip, and changes the inference batch size. It also repeats the frames of
a 25 fps source at 50 fps with lossless video encoding. Both changes preserve
the visible motion and its duration, so the resulting motion and phoneme
probabilities must agree within floating-point tolerance. When the assets are
unavailable, pytest reports that case as skipped.

`LIP3D_PROJECT_ROOT` selects another project checkout for acceptance without
copying the tests. `LIP3D_RECOGNIZER` selects a new checkpoint. Downloads,
temporary derivatives, and performance reports are not committed.

For training acceptance, also set `LIP3D_TEST_MANIFEST` to a manifest with real,
extracted motion in the train, validation, and test splits. Two one-epoch runs
must produce identical predictions when only held-out test answers change.
Continuing an existing model with zero learning rate must preserve predictions,
and inserting intermediate samples of the same physical motion must preserve
the output at the checkpoint's training frame rate. These tiny runs test the
training workflow; their scores are not estimates of recognition accuracy.

Set `LIP3D_TEST_DATA` to an extracted GRID data directory to verify corpus
expansion through `prepare_grid.py`. All existing split assignments must remain
unchanged, requested final split counts must be respected, and conflicting
counts must fail explicitly.
Video speaker directories must match the annotation speaker directories. The
experiment's `s5.zip` contains the recordings annotated as s6; it must not be
mixed into an s5 directory with unrelated s5 annotations. Base training uses
s1 and s3; s2 and s4 are development speakers. The v0.4 final evaluation used S7/S8; v0.5 uses new S9/S10 recordings.
The six additional source speakers are S11–S16, checked against annotation IDs.

Personal calibration tests also use `LIP3D_TEST_MANIFEST`. They check the actual
recording budget, isolation from query answers and motion, and the explicit
requirement for word boundaries when word supervision is requested.

Set `LIP3D_BASE_MANIFEST` to real extracted training recordings from at least two
speakers, plus a non-training recording, to exercise both base-training methods.
For automatic calibration alignment, set `LIP3D_ALIGNMENT_MODEL` to the local
Wav2Vec2 directory and `LIP3D_GRID_DATA` to the extracted corpus. These cases use
real audio and independent corpus word boundaries, including a shifted audio
clock and a missing audio track. No recognition query audio is read.

Reading selection and probability-temperature tests require only the supplied
project assets. They exercise the public CLI and independently compute the
claimed budget and softmax relationships.

For contextual calibration, `LIP3D_TEST_MANIFEST` must contain the real motion
used by the personal-calibration workflow. For personal expression calibration,
set `LIP3D_GEOMETRY_MANIFEST` to a single speaker's calibration manifest whose
motion files were extracted with `--cache-encoder-features`; provide the SPECTRE
checkpoint above. The public commands check the shared reading budget, paired
model provenance, bounded geometry changes, and video/cache agreement.

Speed-mixture acceptance uses the supplied motion example. It independently
recomputes each complete candidate sequence's CTC probability at all three
speeds, then checks the arithmetic mixture and the saved-response decoder.
Short-video acceptance uses the real external video assets to verify that a
truncated clip cannot publish a successful motion cache or recognition result.

## v0.5 asset-backed cases

The new model routes are optional and require their real assets. These variables
are used by the public tests; the source release does not include downloaded
models or recordings.

| Route | Required variables |
| --- | --- |
| SMIRK geometry | `LIP3D_SMIRK_MANIFEST`, `LIP3D_SMIRK_CHECKPOINT`, `LIP3D_FACE_LANDMARKER`, `LIP3D_ADAPTABLE_BASE` |
| THUNDER mesh speech | `LIP3D_MESH_MANIFEST`, `LIP3D_MESH_CHECKPOINT`, `LIP3D_MESH_BACKBONE`, `LIP3D_MESH_GEOMETRY`, `LIP3D_THUNDER_SOURCE`, plus SPECTRE and landmarks above |
| Perceptual mesh | `LIP3D_PERCEPTUAL_CHECKPOINT` (official original), `LIP3D_PERCEPTUAL_SOURCE`, `LIP3D_FLAME_GEOMETRY`, `LIP3D_PERCEPTUAL_MANIFEST`, `LIP3D_THUNDER_SOURCE`, `LIP3D_THUNDER_BACKBONE`, plus SPECTRE and landmarks |

The mesh manifest includes genuine `mesh_features` for calibration and validation
records. The perceptual manifest includes original video paths, two calibration
records and a validation query: that test prepares the official encoder and
re-extracts all video and geometry through the public commands itself.
The same 512-dimensional shape does not make features from different priors
interchangeable; a real THUNDER cache is used to check rejection by the perceptual
readout. Removing query audio must preserve the actual probability arrays.

The new CLI cases were executed by the individual implementation or independent
contract agents on real assets. Their actual logs are in `results/acceptance/` and
`results/experiments/`. The main integration additionally reran the three existing
sequence-mixture cases and original real-video sampling case: 4 passed. A public
round trip also imported a saved LLM reply from the new native-model mixture.
The earlier 36-case result is historical v0.4 evidence, not a claim that the
expanded v0.5 suite was rerun wholesale with every optional asset.

Software acceptance and recognition accuracy are separate results. A claim of
WER below 5% requires a new, complete held-out video-to-text evaluation with
the actual language model; passing this suite does not establish that claim.
