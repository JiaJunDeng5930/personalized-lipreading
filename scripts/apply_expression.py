"""Apply a trained first-stage expression head to cached spatial video outputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lip3d.common import read_jsonl, sha256, write_jsonl
from lip3d.joint import apply_expression_adapter, load_expression_encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--spectre-checkpoint', required=True)
    parser.add_argument('--expression-checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--split', default='validation')
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    from lip3d.spectre import flame_from_spectre
    torch.set_num_threads(args.threads)
    encoder = load_expression_encoder(args.spectre_checkpoint)
    state = torch.load(args.expression_checkpoint, map_location='cpu', weights_only=True)
    base_sha = sha256(args.spectre_checkpoint)
    adapter_sha = sha256(args.expression_checkpoint)
    # DEFENSE: an adapter is valid only with the fixed spatial and temporal weights used in training.
    if state['spectre_sha256'] != base_sha:
        raise ValueError('Expression adapter/SPECTRE checkpoint mismatch')
    apply_expression_adapter(encoder, state)
    rows = [row for row in read_jsonl(args.manifest) if row['split'] == args.split]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    with torch.inference_mode():
        for row in rows:
            with np.load(row['features'], allow_pickle=False) as cache:
                metadata = json.loads(str(cache['metadata']))
                # DEFENSE: external cached features may have been computed with a different model.
                if metadata['checkpoint_sha256'] != base_sha:
                    raise ValueError(f'SPECTRE cache/checkpoint mismatch: {row["id"]}')
                spatial = torch.from_numpy(np.asarray(cache['spectre_spatial'], np.float32))
                base = torch.from_numpy(np.asarray(cache['spectre_base'], np.float32))
                timestamps = np.asarray(cache['timestamps'])
                status = np.asarray(cache['detector_status'])
            values = flame_from_spectre(base, encoder.temporal_forward(spatial))
            metadata['expression_checkpoint_sha256'] = adapter_sha
            path = output / Path(row['features']).name
            np.savez_compressed(path, **{key: value.numpy() for key, value in values.items()},
                                timestamps=timestamps, detector_status=status, metadata=json.dumps(metadata, sort_keys=True))
            manifest.append(dict(row, features=str(path.resolve())))
    write_jsonl(output / 'manifest.jsonl', manifest)
    print(f'Applied the expression head to {len(manifest)} recordings')


if __name__ == '__main__':
    main()
