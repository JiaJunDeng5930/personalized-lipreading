# Genuine 3D speech prior experiment

This pretrained route keeps the requested inference boundary: video → SPECTRE FLAME expression/jaw motion → actual FLAME mouth vertices → THUNDER speech features → phoneme posterior. It does not feed image-teacher features or query audio to the recognizer.

## Software and asset setup

Run commands from the delivered project root. The source and personal readouts are small; the following third-party assets must be obtained separately and are deliberately not bundled.

```sh
python -m pip install -e '.[extract,mesh,mesh-prepare]'
git clone https://github.com/radekd91/thunder upstream/thunder
git -C upstream/thunder checkout c5605dabe2e7c7e7dd1537e2fa166838522bbe3b
curl --fail -L https://download.is.tue.mpg.de/thunder/models/mesh_to_speech/TFHP-MouthToSpeech.zip -o TFHP-MouthToSpeech.zip
curl --fail -L https://download.is.tue.mpg.de/thunder/assets/talking_head/FLAME.zip -o FLAME.zip
unzip TFHP-MouthToSpeech.zip -d upstream-assets
unzip FLAME.zip -d upstream-assets
python scripts/mesh_speech_prepare.py \
  --thunder-source upstream/thunder \
  --checkpoint 'upstream-assets/TFHP-MouthToSpeech/checkpoints/model-epoch=0006-val/loss_total=15.426222801208.ckpt' \
  --flame-model upstream-assets/assets/FLAME/geometry/generic_model.pkl \
  --mouth-selection upstream-assets/assets/FLAME/geometry/mouth_selection_3.txt \
  --output prepared
```

The conversion accepts the measured TFHP release and FLAME files by SHA256 before reading the legacy FLAME pickle. The generated runtime assets are tensor-only. `preparation.json` records the exact hashes; reproducing it in another output directory reproduced both output hashes in this experiment. Review the upstream licenses before uses beyond this research setting; these pretrained assets are not part of this project's source license.

The SPECTRE checkpoint and landmark asset use the existing project's asset setup.

## Training and inference

The existing motion manifest supplies `id`, `speaker`, `split`, `features`, `text`, and calibration/source `word_spans`. The `features` entry points to the existing real 53-dimensional FLAME motion NPZ. Extraction adds `mesh_features`; it does not learn from labels.

```sh
python scripts/mesh_speech.py extract \
  --manifest motion-manifest.jsonl \
  --thunder-source upstream/thunder \
  --backbone prepared/mesh_backbone.pt --geometry prepared/flame_geometry.pt \
  --output speech-features

python scripts/mesh_speech.py adapt \
  --manifest speech-features/manifest.jsonl --source-training \
  --initialize-motion checkpoints/phoneme_adaptable_base.pt \
  --steps 2400 --output source-readout

python scripts/mesh_speech.py adapt \
  --manifest personal-speech-features/manifest.jsonl \
  --initialize-readout source-readout/checkpoint.pt \
  --steps 2400 --budget-seconds 300 --prompt-seconds 1 \
  --output personal-readout

python scripts/mesh_speech.py predict \
  --manifest personal-speech-features/manifest.jsonl \
  --checkpoint personal-readout/checkpoint.pt \
  --split validation --output predictions

python scripts/mesh_speech_video.py \
  --video new-recording.mp4 \
  --spectre-checkpoint spectre_model.tar \
  --landmarks shape_predictor_68_face_landmarks.dat \
  --thunder-source upstream/thunder \
  --backbone prepared/mesh_backbone.pt --geometry prepared/flame_geometry.pt \
  --checkpoint personal-readout/checkpoint.pt \
  --output video-result
```

Source training selects only `train` records and balances source people. Personal training selects only `calibration` records, fits that person's normalization, and enforces actual recorded duration plus the specified prompt overhead. Query text, word intervals, audio and speaker labels are unnecessary for prediction. The full video command exports `phonemes.json`, the posterior array and `llm_request.json`; it intentionally does not report a text result when no language decoder has run.

## Model initialization

The delivered `checkpoints/mesh_speech_tfhp_source.pt` is already trained on the source speakers. Use it as `--initialize-readout` when calibrating a new user; source training is only needed to reproduce or extend the base. Development and final personal heads identify their actual source and asset hashes in their ledgers. Design choices are recorded in ADR 0018 and ADR 0022.
