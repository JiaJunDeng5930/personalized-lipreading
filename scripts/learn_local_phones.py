"""Learn a local motion representation for closed-form personal adaptation."""
import argparse
import json
import torch

from lip3d import local_phone_learning as learning


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=1)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--manifest', required=True)
    prepare.add_argument('--teacher', required=True)
    prepare.add_argument('--output', required=True)
    prepare.add_argument('--alignment-penalty', type=float, default=4.)
    train = commands.add_parser('train')
    train.add_argument('--prepared', required=True)
    train.add_argument('--initialize-from', required=True)
    train.add_argument('--output', required=True)
    train.add_argument('--episodes', type=int, default=800)
    train.add_argument('--warmup', type=int, default=300)
    train.add_argument('--blocks', type=int, default=3)
    train.add_argument('--support-frames', type=int, default=384)
    train.add_argument('--query-recordings', type=int, default=2)
    train.add_argument('--learning-rate', type=float, default=.0003)
    train.add_argument('--budget-seconds', type=float, default=180.)
    train.add_argument('--balance', type=float, default=1.)
    train.add_argument('--sequence-weight', type=float, default=1.)
    train.add_argument('--inner-steps', type=int, default=6)
    train.add_argument('--seed', type=int, default=6143)
    adapt = commands.add_parser('adapt')
    adapt.add_argument('--prepared', required=True)
    adapt.add_argument('--checkpoint', required=True)
    adapt.add_argument('--output', required=True)
    adapt.add_argument('--steps', type=int, default=0)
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
    print(json.dumps(getattr(learning, command)(**args), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
