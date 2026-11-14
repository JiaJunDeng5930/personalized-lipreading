"""Run video → FLAME vertices → pretrained speech features → phonemes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from lip3d.common import save_json, sha256
from lip3d.ctc import log_softmax, posterior_payload
from lip3d.data import features
from lip3d.llm import make_request
from lip3d.mesh_speech import MeshSpeechBackbone, PhoneReadout
from lip3d.spectre import FaceCropper, SpectreEncoder, export_motion, extraction_provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True)
    parser.add_argument('--spectre-checkpoint', required=True)
    parser.add_argument('--landmarks', required=True)
    prior = parser.add_mutually_exclusive_group(required=True)
    prior.add_argument('--thunder-source')
    prior.add_argument('--perceptual-source')
    parser.add_argument('--backbone', required=True)
    parser.add_argument('--geometry', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--precision', choices=['bfloat16', 'float32'], default='bfloat16')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--temperature', type=float, default=1.8)
    parser.add_argument('--beam', type=int, default=64)
    parser.add_argument('--top-n', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / 'run.json', dict(status='running'))
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    # DEFENSE: user-supplied personal weights require the same geometric model and frozen speech prior.
    if (state['schema'] != 'lip3d.mesh-speech-phone.v1'
            or state['backbone_sha256'] != sha256(args.backbone)
            or state['geometry_sha256'] != sha256(args.geometry)):
        raise ValueError('The personal readout requires its matching backbone and geometry')
    encoder = SpectreEncoder(args.spectre_checkpoint, 'cpu', args.precision)
    cropper = FaceCropper(args.landmarks)
    provenance = extraction_provenance(args.spectre_checkpoint, args.landmarks, args.precision)
    load_seconds = time.monotonic() - started
    tick = time.monotonic()
    extraction = export_motion(encoder, cropper, args.video, output / 'motion.npz', provenance, 16)
    motion_seconds = time.monotonic() - tick
    del encoder, cropper
    tick = time.monotonic()
    if args.perceptual_source:
        from lip3d.perceptual_mesh import PerceptualMeshBackbone
        backbone = PerceptualMeshBackbone(args.perceptual_source, args.backbone, args.geometry)
    else:
        backbone = MeshSpeechBackbone(args.thunder_source, args.backbone, args.geometry)
    hidden, times = backbone.extract(output / 'motion.npz')
    metadata = dict(backbone_sha256=backbone.backbone_sha256,
                    geometry_sha256=backbone.geometry_sha256,
                    source_motion_sha256=sha256(output / 'motion.npz'))
    np.savez_compressed(output / 'mesh_features.npz', features=hidden, timestamps=times, metadata=json.dumps(metadata))
    mesh_seconds = time.monotonic() - tick
    tick = time.monotonic()
    readout = PhoneReadout(state['kind']).eval()
    readout.load_state_dict(state['model'], strict=True)
    stats = {key: value.numpy() for key, value in state['stats'].items()}
    with torch.inference_mode():
        inputs = torch.from_numpy(features(hidden, stats, with_deltas=state['kind'] == 'temporal'))[None]
        logits = readout(inputs, torch.tensor([len(hidden)]))[0].numpy()
    log_probs = log_softmax(logits, args.temperature)
    payload = posterior_payload(log_probs, state['symbols'], 'input', args.beam, args.top_n, args.temperature)
    payload['pronunciation_profile'] = 'grid'
    np.savez_compressed(output / 'posterior.npz', logits=logits, log_probs=log_probs.astype(np.float32),
                        symbols=np.asarray(state['symbols']))
    save_json(output / 'phonemes.json', payload)
    save_json(output / 'llm_request.json', make_request(payload, 'compact'))
    save_json(output / 'run.json', dict(
        status='request_exported', input_kind='video', geometry='canonical FLAME vertices',
        readout_sha256=sha256(args.checkpoint), backbone_sha256=backbone.backbone_sha256,
        geometry_sha256=backbone.geometry_sha256, video=extraction,
        timings=dict(spectre_load_seconds=load_seconds, motion_seconds=motion_seconds,
                     mesh_prior_seconds=mesh_seconds, phoneme_seconds=time.monotonic() - tick,
                     total_seconds=time.monotonic() - started),
    ))


if __name__ == '__main__':
    main()
