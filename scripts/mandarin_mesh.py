"""Recognize Mandarin phonetic candidates from one video through genuine 3D motion."""
import argparse
import json

import torch
from lip3d.mandarin_mesh import initialize_source, predict_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=1)
    commands = parser.add_subparsers(dest='command', required=True)
    initialize = commands.add_parser('initialize')
    initialize.add_argument('--english-checkpoint', required=True)
    initialize.add_argument('--manifest', required=True)
    initialize.add_argument('--output', required=True)
    initialize.add_argument('--unit', choices=['initial_final', 'syllable'], default='initial_final')
    initialize.add_argument('--seed', type=int, default=6143)
    predict = commands.add_parser('predict')
    predict.add_argument('--video', required=True)
    predict.add_argument('--checkpoint', required=True)
    predict.add_argument('--smirk-checkpoint', required=True)
    predict.add_argument('--landmarks', required=True)
    predict.add_argument('--thunder-source', required=True)
    predict.add_argument('--backbone', required=True)
    predict.add_argument('--geometry', required=True)
    predict.add_argument('--output', required=True)
    predict.add_argument('--sample-id', default='query')
    predict.add_argument('--beam', type=int, default=64)
    predict.add_argument('--top-n', type=int, default=8)
    args = vars(parser.parse_args())
    torch.set_num_threads(args.pop('threads'))
    command = args.pop('command')
    operation = initialize_source if command == 'initialize' else predict_video
    print(json.dumps(operation(**args), ensure_ascii=False))


if __name__ == '__main__':
    main()
