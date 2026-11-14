"""Learn personal CTC updates and calibrate them with a short known reading."""
from dataclasses import asdict
import argparse
import json

import torch

from lip3d import personal_sequence as learning


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=1)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--manifest', required=True)
    prepare.add_argument('--output', required=True)
    train = commands.add_parser('train')
    train.add_argument('--prepared', required=True)
    train.add_argument('--initialize', required=True)
    train.add_argument('--output', required=True)
    train.add_argument('--tasks', type=int, default=64)
    for name, value in asdict(learning.PersonalSequenceConfig()).items():
        choices = dict(choices=('hidden', 'full')) if name == 'parameterization' else {}
        train.add_argument('--' + name.replace('_', '-'), type=type(value), default=value, **choices)
    adapt = commands.add_parser('adapt')
    adapt.add_argument('--prepared', required=True)
    adapt.add_argument('--checkpoint', required=True)
    adapt.add_argument('--output', required=True)
    adapt.add_argument('--steps', type=int, default=32)
    predict = commands.add_parser('predict')
    predict.add_argument('--manifest', required=True)
    predict.add_argument('--checkpoint', required=True)
    predict.add_argument('--output', required=True)
    evaluate = commands.add_parser('evaluate')
    evaluate.add_argument('--prediction-directory', required=True)
    evaluate.add_argument('--references', required=True)
    evaluate.add_argument('--output', required=True)
    args = vars(parser.parse_args())
    torch.set_num_threads(args.pop('threads'))
    command = args.pop('command')
    if command == 'train':
        args['config'] = learning.PersonalSequenceConfig(**{
            k: args.pop(k) for k in asdict(learning.PersonalSequenceConfig())})
    print(json.dumps(getattr(learning, command)(**args)), flush=True)


if __name__ == '__main__':
    main()
