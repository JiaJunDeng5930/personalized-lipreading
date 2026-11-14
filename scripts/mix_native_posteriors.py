"""Mix complete native-speed CTC distributions from calibrated 3D recognizers."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from lip3d.common import read_jsonl, save_json, sha256, write_jsonl
from lip3d.ctc import posterior_payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', nargs='+', required=True,
                        help='Public prediction directories for the same queries, one per model')
    parser.add_argument('--output', required=True)
    parser.add_argument('--beam', type=int, default=64)
    parser.add_argument('--top-n', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    sources = [Path(path) for path in args.sources]
    indexed, payload_index = [], []
    for source in sources:
        rows = read_jsonl(source / 'predictions.jsonl')
        by_id = {row['id']: row for row in rows}
        # DEFENSE: external batch files with repeated IDs do not identify one posterior per query.
        if not by_id or len(by_id) != len(rows):
            raise ValueError('Expected a nonempty prediction batch with unique IDs')
        indexed.append(by_id)
        payload_index.append({row['id']: row for row in read_jsonl(source / 'blind_payloads.jsonl')})
    # DEFENSE: different prediction partitions must not silently reduce the evaluation denominator.
    if any(set(batch) != set(indexed[0]) for batch in indexed[1:]):
        raise ValueError('All models must predict the same query IDs')

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    predictions, payloads, mapping = [], [], {}
    for identifier in indexed[0]:
        opaque = hashlib.sha256(('lip3d-blind:' + identifier).encode()).hexdigest()[:12]
        mapping[opaque] = identifier
        entries = [batch[identifier] for batch in indexed]
        # DEFENSE: a failed source query has no probability distribution to include in this fixed mixture.
        if any(row['status'] != 'ok' for row in entries):
            predictions.append(dict(id=identifier, opaque_id=opaque, status='failed', phones=[],
                                    error='At least one source model failed this query'))
            continue
        profiles = {payloads[row['opaque_id']]['pronunciation_profile']
                    for payloads, row in zip(payload_index, entries)}
        # DEFENSE: different letter-pronunciation policies would make imported text use inconsistent phone targets.
        if len(profiles) != 1:
            raise ValueError('Source pronunciation profiles differ')
        views, symbols, input_hashes = [], None, []
        for source, row in zip(sources, entries):
            path = source / (row['opaque_id'] + '.npz')
            with np.load(path, allow_pickle=False) as archive:
                current_symbols = archive['symbols'].tolist()
                # DEFENSE: equal-shaped arrays can still use different phone inventories or column orders.
                if symbols is not None and symbols != current_symbols:
                    raise ValueError('Source phoneme inventories differ')
                symbols = current_symbols
                if 'speed_scales' in archive:
                    native = np.flatnonzero(archive['speed_scales'] == 1.0)
                    # DEFENSE: a speed-only export without its original clock has no native view for this recipe.
                    if len(native) != 1:
                        raise ValueError('Expected exactly one native-speed view')
                    values = archive[f'log_probs_{int(native[0])}']
                else:
                    values = archive['log_probs']
                views.append(values.astype(np.float64))
            input_hashes.append(sha256(path))
        # Mixing complete sequences preserves each recognizer's learned CTC alignment.
        # Averaging individual frames would require an alignment that these models do not share.
        payload = posterior_payload(tuple(views), symbols, opaque, args.beam, args.top_n)
        payload['pronunciation_profile'] = profiles.pop()
        payload['mixture_weights'] = [1 / len(views)] * len(views)
        payload['input_posteriors_sha256'] = input_hashes
        payload['mixture_basis'] = 'One native-speed sequence distribution per model; no additional temperature scaling'
        arrays = {f'log_probs_{index}': values.astype(np.float32) for index, values in enumerate(views)}
        arrays.update(symbols=np.asarray(symbols), mixture_weights=np.asarray(payload['mixture_weights']))
        np.savez_compressed(output / f'{opaque}.npz', **arrays)
        payloads.append(payload)
        predictions.append(dict(id=identifier, opaque_id=opaque, status='ok',
                                phones=payload['candidates'][0]['phones']))
    write_jsonl(output / 'predictions.jsonl', predictions)
    write_jsonl(output / 'blind_payloads.jsonl', payloads)
    save_json(output / 'private_id_map.json', mapping)
    save_json(output / 'run.json', dict(
        samples=len(predictions), failed=sum(row['status'] != 'ok' for row in predictions),
        source_prediction_sha256=[sha256(source / 'predictions.jsonl') for source in sources],
        beam=args.beam, top_n=args.top_n,
        combination='Equal mixture of complete native-speed CTC sequence probabilities'))
    print(json.dumps(dict(samples=len(predictions), models=len(sources))), flush=True)


if __name__ == '__main__':
    main()
