"""Video-only Mandarin recognition through the evaluated SPECTRE/FLAME geometry."""
import argparse
import json
import torch

from lip3d.mandarin_spectre import predict_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--video', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--spectre-checkpoint', required=True)
    parser.add_argument('--landmarks', required=True)
    parser.add_argument('--thunder-source', required=True)
    parser.add_argument('--backbone', required=True)
    parser.add_argument('--geometry', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--sample-id', default='query')
    parser.add_argument('--beam', type=int, default=64)
    parser.add_argument('--top-n', type=int, default=8)
    parser.add_argument('--window-seconds', type=float)
    args = vars(parser.parse_args())
    torch.set_num_threads(args.pop('threads'))
    print(json.dumps(predict_video(**args), ensure_ascii=False))


if __name__ == '__main__':
    main()
