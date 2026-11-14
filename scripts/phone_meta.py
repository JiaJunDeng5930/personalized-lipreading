"""Learn and apply an IPA base evaluated after a bounded personal reading session."""
import argparse
import json
from dataclasses import asdict

import torch

from lip3d.phone_meta import MetaConfig, adapt, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=1)
    commands = parser.add_subparsers(dest='command', required=True)
    training = commands.add_parser('train')
    training.add_argument('--manifest', required=True)
    training.add_argument('--initialize', required=True)
    training.add_argument('--output', required=True)
    training.add_argument('--method', choices=['first-order-maml', 'supervised'], default='first-order-maml')
    training.add_argument('--episodes', type=int, default=400)
    training.add_argument('--budget-seconds', type=float, default=180)
    training.add_argument('--prompt-overhead-seconds', type=float, default=1)
    training.add_argument('--query-size', type=int, default=4)
    training.add_argument('--inner-steps', type=int, default=8)
    training.add_argument('--inner-batch-size', type=int, default=4)
    training.add_argument('--inner-lr', dest='inner_learning_rate', type=float, default=.001)
    training.add_argument('--lr', dest='learning_rate', type=float, default=.0003)
    training.add_argument('--inner-trainable', choices=['all', 'head'], default='all')
    training.add_argument('--no-augment', dest='augment', action='store_false')
    training.add_argument('--seed', type=int, default=6143)
    calibration = commands.add_parser('adapt')
    calibration.add_argument('--manifest', required=True)
    calibration.add_argument('--initialize', required=True)
    calibration.add_argument('--output', required=True)
    calibration.add_argument('--steps', type=int)
    calibration.add_argument('--budget-seconds', type=float)
    args = vars(parser.parse_args())
    torch.set_num_threads(args.pop('threads'))
    command = args.pop('command')
    if command == 'train':
        parameters = {key: args.pop(key) for key in asdict(MetaConfig())}
        report = train(**args, config=MetaConfig(**parameters))
    else:
        report = adapt(**args)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
