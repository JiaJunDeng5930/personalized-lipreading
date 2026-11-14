"""Prepare visual training targets using calibration audio, never query audio."""
import argparse
import json
import torch

from lip3d.audio_phone_targets import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--audio-directory', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model-name', default='uni2005')
    parser.add_argument('--target-mode', choices=['occupancy', 'duration'], default='occupancy')
    parser.add_argument('--threads', type=int, default=1)
    args = vars(parser.parse_args())
    torch.set_num_threads(args.pop('threads'))
    print(json.dumps(prepare(**args)), flush=True)


if __name__ == '__main__':
    main()
