"""Extract, calibrate and recognize phonemes with a frozen true 3D speech prior."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from lip3d.common import read_jsonl, save_json, sha256, write_jsonl
from lip3d.ctc import greedy, log_softmax, posterior_payload
from lip3d.data import features
from lip3d.mesh_speech import MeshSpeechBackbone, PhoneReadout, fit_phone_readout, load_mesh_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    extract = commands.add_parser('extract')
    extract.add_argument('--manifest', required=True)
    prior = extract.add_mutually_exclusive_group(required=True)
    prior.add_argument('--thunder-source')
    prior.add_argument('--perceptual-source')
    extract.add_argument('--backbone', required=True)
    extract.add_argument('--geometry', required=True)
    extract.add_argument('--output', required=True)
    adapt = commands.add_parser('adapt')
    adapt.add_argument('--manifest', required=True)
    adapt.add_argument('--output', required=True)
    adapt.add_argument('--kind', choices=['linear', 'temporal'], default='temporal')
    adapt.add_argument('--steps', type=int, default=2400)
    adapt.add_argument('--learning-rate', type=float, default=0.001)
    adapt.add_argument('--batch-size', type=int, default=16)
    adapt.add_argument('--budget-seconds', type=float, default=300)
    adapt.add_argument('--prompt-seconds', type=float, default=1)
    adapt.add_argument('--no-word-aux', action='store_true')
    initialization = adapt.add_mutually_exclusive_group()
    initialization.add_argument('--initialize-motion')
    initialization.add_argument('--initialize-readout')
    adapt.add_argument('--source-training', action='store_true',
                       help='Train a phoneme readout on the source train partition before personal calibration')
    predict = commands.add_parser('predict')
    predict.add_argument('--manifest', required=True)
    predict.add_argument('--checkpoint', required=True)
    predict.add_argument('--output', required=True)
    predict.add_argument('--split', default='test')
    predict.add_argument('--temperature', type=float, default=1.8)
    predict.add_argument('--beam', type=int, default=64)
    predict.add_argument('--top-n', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(args.manifest)
    if args.command == 'extract':
        if args.perceptual_source:
            from lip3d.perceptual_mesh import PerceptualMeshBackbone
            model = PerceptualMeshBackbone(args.perceptual_source, args.backbone, args.geometry)
        else:
            model = MeshSpeechBackbone(args.thunder_source, args.backbone, args.geometry)
        exported = []
        started = time.monotonic()
        for index, row in enumerate(rows):
            path = output / (hashlib.sha256(row['id'].encode()).hexdigest()[:16] + '.npz')
            metadata = dict(backbone_sha256=model.backbone_sha256,
                            geometry_sha256=model.geometry_sha256, source_motion_sha256=sha256(row['features']))
            if path.exists():
                _, _, cached = load_mesh_features(path, model.backbone_sha256, model.geometry_sha256)
                # DEFENSE: an interrupted extraction can be resumed after its input motion changed.
                if cached != metadata:
                    raise ValueError(f'Cached mesh features have different source motion: {row["id"]}')
            else:
                hidden, times = model.extract(row['features'])
                temporary = path.with_suffix('.tmp.npz')
                np.savez_compressed(temporary, features=hidden, timestamps=times, metadata=json.dumps(metadata))
                temporary.replace(path)
            exported.append(dict(row, mesh_features=str(path.resolve())))
            if index % 25 == 0:
                print(json.dumps(dict(completed=index + 1, total=len(rows), seconds=time.monotonic() - started)), flush=True)
        write_jsonl(output / 'manifest.jsonl', exported)
        save_json(output / 'run.json', dict(samples=len(rows), seconds=time.monotonic() - started,
                                          backbone_sha256=model.backbone_sha256, geometry_sha256=model.geometry_sha256))
    elif args.command == 'adapt':
        state, report = fit_phone_readout(
            rows, kind=args.kind, steps=args.steps, learning_rate=args.learning_rate,
            batch_size=args.batch_size, budget_seconds=args.budget_seconds,
            prompt_seconds=args.prompt_seconds, word_aux=not args.no_word_aux,
            initialize_motion=args.initialize_motion,
            initialize_readout=args.initialize_readout,
            training_split='train' if args.source_training else 'calibration',
            progress=lambda record: print(json.dumps(record), flush=True),
        )
        report['manifest_sha256'] = sha256(args.manifest)
        torch.save(state, output / 'checkpoint.pt')
        report['checkpoint_sha256'] = sha256(output / 'checkpoint.pt')
        save_json(output / 'training.json', report)
    else:
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        # DEFENSE: unrelated public checkpoint formats do not define this phoneme readout.
        if state['schema'] != 'lip3d.mesh-speech-phone.v1':
            raise ValueError('Unknown mesh speech checkpoint schema')
        model = PhoneReadout(state['kind']).eval()
        model.load_state_dict(state['model'], strict=True)
        stats = {key: value.numpy() for key, value in state['stats'].items()}
        predictions, payloads, mapping = [], [], {}
        with torch.inference_mode():
            for row in rows:
                if row['split'] != args.split:
                    continue
                opaque = hashlib.sha256(('lip3d-blind:' + row['id']).encode()).hexdigest()[:12]
                raw, _, _ = load_mesh_features(row['mesh_features'], state['backbone_sha256'], state['geometry_sha256'])
                inputs = torch.from_numpy(features(raw, stats, with_deltas=state['kind'] == 'temporal'))[None]
                logits = model(inputs, torch.tensor([len(raw)]))[0].numpy()
                log_probs = log_softmax(logits, args.temperature)
                payload = posterior_payload(log_probs, state['symbols'], opaque, args.beam, args.top_n, args.temperature)
                payload['pronunciation_profile'] = 'grid'
                np.savez_compressed(output / f'{opaque}.npz', log_probs=log_probs.astype(np.float32),
                                    logits=logits, symbols=np.asarray(state['symbols']))
                payloads.append(payload)
                predictions.append(dict(id=row['id'], opaque_id=opaque, status='ok',
                                        phones=[state['symbols'][i] for i in greedy(log_probs)]))
                mapping[opaque] = row['id']
        # DEFENSE: selecting the wrong manifest split otherwise creates a successful zero-query result.
        if not predictions:
            raise ValueError(f'No queries found for split {args.split!r}')
        write_jsonl(output / 'predictions.jsonl', predictions)
        write_jsonl(output / 'blind_payloads.jsonl', payloads)
        save_json(output / 'private_id_map.json', mapping)
        save_json(output / 'run.json', dict(samples=len(predictions), checkpoint_sha256=sha256(args.checkpoint),
                                          temperature=args.temperature, beam=args.beam, top_n=args.top_n))


if __name__ == '__main__':
    main()
