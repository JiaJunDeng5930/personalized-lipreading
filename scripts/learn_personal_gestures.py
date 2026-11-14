"""Fit personally calibrated, asynchronous visual gesture streams and score IPA."""
import argparse
import json

import torch

from lip3d import personal_gestures as learning


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=1)
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train')
    train.add_argument('--prepared', required=True)
    train.add_argument('--output', required=True)
    train.add_argument('--representation', choices=['flame', 'mouth'], default='flame')
    train.add_argument('--coordinates-directory')
    train.add_argument('--warmup', type=int, default=200)
    train.add_argument('--episodes', type=int, default=200)
    train.add_argument('--inner-steps', type=int, default=4)
    train.add_argument('--inner-rate', type=float, default=.5)
    train.add_argument('--budget-seconds', type=float, default=180.)
    train.add_argument('--learning-rate', type=float, default=.001)
    train.add_argument('--seed', type=int, default=8513)
    train.add_argument('--blocks', type=int, default=3)
    adapt = commands.add_parser('adapt')
    adapt.add_argument('--prepared', required=True)
    adapt.add_argument('--checkpoint', required=True)
    adapt.add_argument('--output', required=True)
    adapt.add_argument('--coordinates-directory')
    adapt.add_argument('--steps', type=int)
    adapt.add_argument('--learning-rate', type=float)
    predict = commands.add_parser('predict')
    predict.add_argument('--manifest', required=True)
    predict.add_argument('--checkpoint', required=True)
    predict.add_argument('--output', required=True)
    predict.add_argument('--coordinates-directory')
    predict.add_argument('--neutral', action='store_true')
    score = commands.add_parser('score-candidates')
    score.add_argument('--prediction-directory', required=True)
    score.add_argument('--candidates', required=True)
    score.add_argument('--output', required=True)
    evaluate = commands.add_parser('evaluate')
    evaluate.add_argument('--prediction-directory', required=True)
    evaluate.add_argument('--references', required=True)
    evaluate.add_argument('--output', required=True)
    args = vars(parser.parse_args())
    torch.set_num_threads(args.pop('threads'))
    method = args.pop('command').replace('-', '_')
    print(json.dumps(getattr(learning, method)(**args), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
