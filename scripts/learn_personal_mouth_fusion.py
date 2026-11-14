"""Learn short personal calibration from two complementary 3D observations."""
import argparse
from dataclasses import asdict
import json

import torch

from lip3d import personal_mouth_fusion as learning
from lip3d.personal_sequence import PersonalSequenceConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=1)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--manifest', required=True)
    prepare.add_argument('--mouth-root', required=True)
    prepare.add_argument('--output', required=True)
    prepare.add_argument('--available-only', action='store_true')
    prepare.add_argument('--representation', choices=('measurements', 'landmarks'), default='measurements')
    train = commands.add_parser('train')
    train.add_argument('--prepared', required=True)
    train.add_argument('--initialize', required=True)
    train.add_argument('--output', required=True)
    train.add_argument('--tasks', type=int, default=64)
    defaults = PersonalSequenceConfig(learning_rate=.001, modulation_learning_rate=0.)
    training_options = ('budget_seconds', 'inner_steps', 'inner_batch_size',
                        'code_learning_rate', 'code_penalty', 'query_size',
                        'learning_rate', 'seed')
    for name in training_options:
        value = getattr(defaults, name)
        train.add_argument('--' + name.replace('_', '-'), type=type(value), default=value)
    adapt = commands.add_parser('adapt')
    adapt.add_argument('--prepared', required=True)
    adapt.add_argument('--checkpoint', required=True)
    adapt.add_argument('--output', required=True)
    adapt.add_argument('--steps', type=int, default=32)
    predict = commands.add_parser('predict')
    predict.add_argument('--manifest', required=True)
    predict.add_argument('--mouth-root', required=True)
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
        args['config'] = PersonalSequenceConfig(**{
            **asdict(defaults), **{k: args.pop(k) for k in training_options}})
    print(json.dumps(getattr(learning, command)(**args)), flush=True)


if __name__ == '__main__':
    main()
