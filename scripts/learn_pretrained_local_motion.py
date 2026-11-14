"""Prepare pretrained 3D geometry or local motion for short IPA calibration."""
import argparse
import json

import torch

from lip3d import pretrained_local_motion as learning


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=1)
    commands = parser.add_subparsers(dest='command', required=True)
    encoder = commands.add_parser('prepare-encoder')
    encoder.add_argument('--checkpoint', required=True)
    encoder.add_argument('--mouth-selection', required=True)
    encoder.add_argument('--output', required=True)
    window_encoder = commands.add_parser('prepare-window-encoder')
    window_encoder.add_argument('--checkpoint', required=True)
    window_encoder.add_argument('--thunder-source', required=True)
    window_encoder.add_argument('--output', required=True)
    extract = commands.add_parser('extract')
    extract.add_argument('--manifest', required=True)
    extract.add_argument('--encoder', required=True)
    extract.add_argument('--geometry', required=True)
    extract.add_argument('--output', required=True)
    affine = commands.add_parser('extract-affine')
    affine.add_argument('--manifest', required=True)
    affine.add_argument('--mapping', required=True)
    affine.add_argument('--output', required=True)
    windows = commands.add_parser('extract-windows')
    windows.add_argument('--manifest', required=True)
    windows.add_argument('--frame-encoder', required=True)
    windows.add_argument('--window-encoder', required=True)
    windows.add_argument('--geometry', required=True)
    windows.add_argument('--thunder-source', required=True)
    windows.add_argument('--output', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--manifest', required=True)
    prepare.add_argument('--output', required=True)
    extend = commands.add_parser('extend')
    extend.add_argument('--checkpoint', required=True)
    extend.add_argument('--output', required=True)
    predict = commands.add_parser('predict')
    predict.add_argument('--manifest', required=True)
    predict.add_argument('--checkpoint', required=True)
    predict.add_argument('--output', required=True)
    args = vars(parser.parse_args())
    torch.set_num_threads(args.pop('threads'))
    method = args.pop('command').replace('-', '_')
    print(json.dumps(getattr(learning, method)(**args)), flush=True)


if __name__ == '__main__':
    main()
