"""Reuse an English articulation head with explicitly ambiguous Mandarin codes."""
import argparse
import json
import torch

from lip3d.mandarin_phone_transfer import describe, initialize, window_readings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=1)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('inventory')
    calibration = commands.add_parser('initialize')
    calibration.add_argument('--english-checkpoint', required=True)
    calibration.add_argument('--manifest', required=True)
    calibration.add_argument('--output', required=True)
    calibration.add_argument('--budget-seconds', type=float, default=300)
    calibration.add_argument('--prompt-overhead-seconds', type=float, default=1)
    windows = commands.add_parser('windows')
    windows.add_argument('--manifest', required=True)
    windows.add_argument('--output', required=True)
    windows.add_argument('--seconds', type=float, default=2)
    windows.add_argument('--minimum-seconds', type=float, default=1)
    args = vars(parser.parse_args())
    torch.set_num_threads(args.pop('threads'))
    command = args.pop('command')
    result = dict(inventory=describe, initialize=initialize, windows=window_readings)[command](**args)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
