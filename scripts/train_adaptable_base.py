"""Train a phoneme base for later calibration on a new person's short reading."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from lip3d.base_training import BaseTrainingConfig, train_adaptable_base
from lip3d.common import choose_device, read_jsonl, save_json, sha256, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--initialize', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--method', choices=['supervised', 'first-order-maml'], default='supervised')
    parser.add_argument('--episodes', type=int, default=400)
    parser.add_argument('--support-size', type=int, default=45)
    parser.add_argument('--budget-seconds', type=float, default=180,
                        help='Maximum episode calibration duration, including one second per prompt')
    parser.add_argument('--query-size', type=int, default=24)
    parser.add_argument('--inner-steps', type=int, default=10)
    parser.add_argument('--inner-word-aux', action='store_true',
                        help='Use provided support word boundaries during the inner calibration')
    parser.add_argument('--inner-lr', type=float, default=0.001)
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--inner-batch-size', type=int, default=16)
    parser.add_argument('--no-augment', action='store_true')
    parser.add_argument('--seed', type=int, default=6143)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = BaseTrainingConfig(
        method=args.method, episodes=args.episodes, support_size=args.support_size,
        budget_seconds=args.budget_seconds,
        query_size=args.query_size, inner_steps=args.inner_steps, inner_word_aux=args.inner_word_aux,
        inner_learning_rate=args.inner_lr, learning_rate=args.lr,
        inner_batch_size=args.inner_batch_size, augment=not args.no_augment, seed=args.seed,
    )

    def progress(record):
        with (output / 'episodes.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record) + '\n')
        if record['episode'] == 1 or record['episode'] % 25 == 0:
            print(json.dumps({key: record[key] for key in
                              ('episode', 'speaker', 'query_nll_per_target', 'seconds')}), flush=True)

    state, report = train_adaptable_base(
        torch.load(args.initialize, map_location='cpu', weights_only=True),
        read_jsonl(args.manifest), config, choose_device(args.device), progress,
    )
    report['initialization_sha256'] = sha256(args.initialize)
    report['manifest_sha256'] = sha256(args.manifest)
    state['initialization_sha256'] = report['initialization_sha256']
    state['manifest_sha256'] = report['manifest_sha256']
    torch.save(state, output / 'checkpoint.pt')
    report['checkpoint_sha256'] = sha256(output / 'checkpoint.pt')
    write_jsonl(output / 'episodes.jsonl', report.pop('trace'))
    save_json(output / 'training.json', report)
    print(json.dumps({key: report[key] for key in
                      ('training_speakers', 'recordings', 'episodes', 'seconds', 'checkpoint_sha256')}),
          flush=True)


if __name__ == '__main__':
    main()
