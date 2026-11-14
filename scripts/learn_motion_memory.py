"""Train and use a personal local-motion IPA memory with independent events."""
import argparse
import json
import torch

from lip3d import motion_memory as learning


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=1)
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train')
    train.add_argument('--prepared', required=True)
    train.add_argument('--initialize-from', required=True)
    train.add_argument('--output', required=True)
    train.add_argument('--episodes', type=int, default=600)
    train.add_argument('--learning-rate', type=float, default=.0003)
    train.add_argument('--budget-seconds', type=float, default=180.)
    train.add_argument('--seed', type=int, default=9071)
    adapt = commands.add_parser('adapt')
    adapt.add_argument('--prepared', required=True)
    adapt.add_argument('--checkpoint', required=True)
    adapt.add_argument('--output', required=True)
    adapt.add_argument('--steps', type=int, default=0)
    adapt.add_argument('--learning-rate', type=float, default=.001)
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
    print(json.dumps(getattr(learning, command)(**args)), flush=True)


if __name__ == '__main__':
    main()
