"""Learn local IPA identity and firing density for quick personal adaptation."""
import argparse
import json
import torch

from lip3d import local_phone_events as learning


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=1)
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train')
    train.add_argument('--prepared', required=True)
    train.add_argument('--initialize-from', required=True)
    train.add_argument('--output', required=True)
    train.add_argument('--episodes', type=int, default=600)
    train.add_argument('--warmup', type=int, default=200)
    train.add_argument('--blocks', type=int, default=3)
    train.add_argument('--inner-steps', type=int, default=3)
    train.add_argument('--learning-rate', type=float, default=.0003)
    train.add_argument('--budget-seconds', type=float, default=180.)
    train.add_argument('--seed', type=int, default=6143)
    adapt = commands.add_parser('adapt')
    adapt.add_argument('--prepared', required=True)
    adapt.add_argument('--checkpoint', required=True)
    adapt.add_argument('--output', required=True)
    refine = commands.add_parser('refine')
    refine.add_argument('--prepared', required=True)
    refine.add_argument('--checkpoint', required=True)
    refine.add_argument('--output', required=True)
    refine.add_argument('--epochs', type=int, default=20)
    refine.add_argument('--learning-rate', type=float, default=.0003)
    refine.add_argument('--seed', type=int, default=6143)
    meta = commands.add_parser('meta-refine')
    meta.add_argument('--prepared', required=True)
    meta.add_argument('--checkpoint', required=True)
    meta.add_argument('--output', required=True)
    meta.add_argument('--tasks', type=int, default=60)
    meta.add_argument('--personal-epochs', type=int, default=20)
    meta.add_argument('--personal-learning-rate', type=float, default=.0003)
    meta.add_argument('--learning-rate', type=float, default=.0001)
    meta.add_argument('--budget-seconds', type=float, default=180.)
    meta.add_argument('--seed', type=int, default=7391)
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
    command = args.pop('command').replace('-', '_')
    print(json.dumps(getattr(learning, command)(**args), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
