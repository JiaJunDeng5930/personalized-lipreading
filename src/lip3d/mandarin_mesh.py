"""Compose raw video, reconstructible FLAME motion and a Mandarin mesh readout."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from .common import read_jsonl, save_json, seed_all, sha256, write_jsonl
from .mandarin import LABEL_VERSION, symbols
from .mandarin_training import load_observation, predict
from .mesh_speech import MeshSpeechBackbone
from .model import ModelConfig, MotionCTC


def initialize_source(english_checkpoint, manifest, output, unit='initial_final', seed=6143):
    """Transfer temporal articulation weights while resetting the pronunciation alphabet."""
    rows = [r for r in read_jsonl(manifest) if r['split'] == 'train']
    # DEFENSE: using a personal or query partition to define a source initializer
    # would break the experiment's source/personal separation.
    if not rows:
        raise ValueError('A source-training observation is required for transfer')
    _, _, identity = load_observation(rows[0])
    previous = torch.load(english_checkpoint, map_location='cpu', weights_only=True)
    # DEFENSE: the public initializer accepts checkpoints with incompatible
    # readout kinds or mesh encoders despite identical feature dimensions.
    if (previous['schema'] != 'lip3d.mesh-speech-phone.v1' or
            previous['kind'] != 'temporal' or identity['representation'] != 'mesh_speech' or
            previous['backbone_sha256'] != identity['backbone_sha256'] or
            previous['geometry_sha256'] != identity['flame_sha256']):
        raise ValueError('Expected a temporal English readout of the same frozen mesh prior')
    seed_all(seed)
    alphabet = symbols(unit)
    config = ModelConfig(input_dim=1024, symbols=len(alphabet))
    model = MotionCTC(config)
    weights = {name.removeprefix('model.'): value
               for name, value in previous['model'].items()
               if not name.startswith('model.head.')}
    weights.update({name: value for name, value in model.state_dict().items()
                    if name.startswith('head.')})
    model.load_state_dict(weights, strict=True)
    # The existing source-continuation operation analytically rebases these
    # coordinates to Chinese source statistics before taking its first step.
    state = dict(schema='lip3d.mandarin-ctc.v1', model=model.state_dict(),
        config=asdict(config), unit=unit, symbols=alphabet, label_version=LABEL_VERSION,
        geometry_identity=identity, stats=previous['stats'], frame_rate=50.0,
        training_ids=[], manifest_sha256=sha256(manifest), base_sha256=None,
        initializer_sha256=sha256(english_checkpoint),
        transfer=dict(source='English mesh-speech temporal readout', reset='Mandarin output layer',
                      chinese_updates=0, seed=seed))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    temporary = output/'checkpoint.tmp.pt'
    torch.save(state, temporary)
    temporary.replace(output/'checkpoint.pt')
    report = dict(english_checkpoint_sha256=sha256(english_checkpoint),
        checkpoint_sha256=sha256(output/'checkpoint.pt'), observation_identity=identity,
        unit=unit, seed=seed, transfer=state['transfer'])
    save_json(output/'run.json', report)
    return report


def predict_video(video, checkpoint, smirk_checkpoint, landmarks, thunder_source,
                  backbone, geometry, output, sample_id='query', beam=64, top_n=8):
    from .smirk_geometry import SmirkExtractor

    def reconstruct(source, destination):
        extractor = SmirkExtractor(smirk_checkpoint, landmarks)
        try:
            return extractor.extract(source, destination)
        finally:
            extractor.close()

    return predict_reconstructed_video(video, checkpoint, reconstruct, thunder_source,
                                       backbone, geometry, output, sample_id, beam, top_n)


def predict_reconstructed_video(video, checkpoint, reconstruct, thunder_source,
                                backbone, geometry, output, sample_id='query',
                                beam=64, top_n=8, window_seconds=None):
    """Share mesh recognition while each reconstruction owns its model lifetime."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    motion = output/'motion.npz'
    extraction = reconstruct(video, motion)
    prior = MeshSpeechBackbone(thunder_source, backbone, geometry)
    hidden, times = prior.extract(motion)
    metadata = dict(backbone_sha256=prior.backbone_sha256,
                    geometry_sha256=prior.geometry_sha256,
                    source_motion_sha256=sha256(motion))
    mesh = output/'mesh_features.npz'
    temporary = output/'mesh_features.tmp.npz'
    np.savez_compressed(temporary, features=hidden, timestamps=times,
                        metadata=json.dumps(metadata))
    temporary.replace(mesh)
    del prior
    manifest = output/'query.jsonl'
    # The public query record contains observations only; no transcription,
    # acoustic track or calibration alignment enters the recognizer.
    write_jsonl(manifest, [dict(id=sample_id, split='test', features=str(motion.resolve()),
                               mesh_features=str(mesh.resolve()))])
    predict(manifest, checkpoint, output/'prediction', beam=beam, top_n=top_n,
            window_seconds=window_seconds)
    report = dict(video_sha256=sha256(video), checkpoint_sha256=sha256(checkpoint),
                  video_seconds=extraction['recorded_seconds'], extraction=extraction,
                  prior=metadata, seconds=time.perf_counter()-started,
                  input='video RGB frames -> FLAME expression/jaw -> FLAME mouth vertices -> frozen mesh speech features',
                  predictions=str((output/'prediction/predictions.jsonl').resolve()))
    save_json(output/'run.json', report)
    return report
