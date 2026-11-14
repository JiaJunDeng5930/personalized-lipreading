"""Extract head-normalized 3D mouth motion and learn a short-context IPA model."""
import argparse
import json
import torch

from lip3d import mouth_geometry_model as workflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=1)
    commands = parser.add_subparsers(dest='command', required=True)
    extraction = commands.add_parser('extract')
    extraction.add_argument('--manifest', required=True)
    extraction.add_argument('--video-root', required=True)
    extraction.add_argument('--landmarks', required=True)
    extraction.add_argument('--output', required=True)
    extraction.add_argument('--per-speaker', type=int)
    training = commands.add_parser('train')
    training.add_argument('--manifest', required=True)
    training.add_argument('--output', required=True)
    training.add_argument('--steps', type=int, default=800)
    training.add_argument('--meta-steps', type=int, default=100)
    training.add_argument('--width', type=int, default=96)
    training.add_argument('--seed', type=int, default=6143)
    training.add_argument('--initialize')
    training.add_argument('--teacher')
    adaptation = commands.add_parser('adapt')
    adaptation.add_argument('--manifest', required=True)
    adaptation.add_argument('--checkpoint', required=True)
    adaptation.add_argument('--output', required=True)
    adaptation.add_argument('--steps', type=int, default=2)
    adaptation.add_argument('--learning-rate', type=float, default=.002)
    adaptation.add_argument('--teacher')
    events = commands.add_parser('calibrate-events')
    events.add_argument('--manifest', required=True)
    events.add_argument('--checkpoint', required=True)
    events.add_argument('--output', required=True)
    inference = commands.add_parser('predict')
    inference.add_argument('--manifest', required=True)
    inference.add_argument('--checkpoint', required=True)
    inference.add_argument('--output', required=True)
    scoring = commands.add_parser('evaluate')
    scoring.add_argument('--manifest', required=True)
    scoring.add_argument('--predictions', required=True)
    scoring.add_argument('--output', required=True)
    arguments = vars(parser.parse_args())
    torch.set_num_threads(arguments.pop('threads'))
    function = getattr(workflow, arguments.pop('command').replace('-', '_'))
    print(json.dumps(function(**arguments), ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
