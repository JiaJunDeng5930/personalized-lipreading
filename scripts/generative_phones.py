"""Train, personalize and decode local generative 3D-to-IPA models."""
import argparse
import json
import torch

from lip3d.generative_phones import DensityConfig, train, adapt, predict, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=1)
    commands = parser.add_subparsers(dest='command', required=True)
    training = commands.add_parser('train')
    training.add_argument('--manifest', required=True)
    training.add_argument('--output', required=True)
    training.add_argument('--rank', type=int, default=24)
    training.add_argument('--components', type=int, default=2)
    training.add_argument('--window', type=int, default=2)
    training.add_argument('--iterations', type=int, default=8)
    training.add_argument('--relevance', type=float, default=12.)
    training.add_argument('--covariance-prior', type=float, default=.15)
    training.add_argument('--motion-encoder')
    training.add_argument('--alignment-cache')
    personal = commands.add_parser('adapt')
    personal.add_argument('--manifest', required=True)
    personal.add_argument('--base', required=True)
    personal.add_argument('--output', required=True)
    personal.add_argument('--iterations', type=int, default=6)
    personal.add_argument('--relevance', type=float, default=24.)
    personal.add_argument('--alignment-cache')
    inference = commands.add_parser('predict')
    inference.add_argument('--manifest', required=True)
    inference.add_argument('--checkpoint', required=True)
    inference.add_argument('--output', required=True)
    inference.add_argument('--beam', type=int, default=8)
    scoring = commands.add_parser('score')
    scoring.add_argument('--manifest', required=True)
    scoring.add_argument('--prediction', required=True)
    scoring.add_argument('--output', required=True)
    arguments = vars(parser.parse_args())
    torch.set_num_threads(arguments.pop('threads'))
    command = arguments.pop('command')
    if command == 'train':
        config = DensityConfig(**{key: arguments.pop(key) for key in DensityConfig.__dataclass_fields__})
        train(**arguments, config=config)
    elif command == 'adapt':
        adapt(**arguments)
    else:
        result = dict(predict=predict, score=score)[command](**arguments)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
