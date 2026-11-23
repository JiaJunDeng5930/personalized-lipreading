"""Train a motion-only Mandarin base, calibrate one speaker, or export phonetic evidence."""
import argparse
import json
import torch

from lip3d.mandarin import UNITS, labels
from lip3d.mandarin_training import train, predict, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=1)
    commands = parser.add_subparsers(dest='command', required=True)
    label = commands.add_parser('labels')
    label.add_argument('--text', required=True)
    label.add_argument('--unit', choices=UNITS, default='ipa')
    training = commands.add_parser('train')
    training.add_argument('--manifest', required=True)
    training.add_argument('--output', required=True)
    training.add_argument('--unit', choices=UNITS, default='ipa')
    training.add_argument('--steps', type=int, default=1200)
    training.add_argument('--batch-size', type=int, default=8)
    training.add_argument('--lr', type=float, default=.001)
    training.add_argument('--seed', type=int, default=6143)
    training.add_argument('--base')
    training.add_argument('--initialize')
    training.add_argument('--budget-seconds', type=float, default=300)
    training.add_argument('--prompt-overhead-seconds', type=float, default=1)
    training.add_argument('--span-weight', type=float, default=0)
    training.add_argument('--span-warmup-steps', type=int, default=0)
    training.add_argument('--width', type=int, default=64)
    training.add_argument('--hidden', type=int, default=64, help='GRU hidden size; applies only to gru')
    training.add_argument('--layers', type=int, default=2, help='GRU depth or temporal dilation cycles')
    training.add_argument('--architecture', choices=['gru', 'temporal', 'articulatory', 'history-ctc'])
    training.add_argument('--freeze-visual', action='store_true',
                          help='Fit only the history head of an initialized history-ctc model')
    training.add_argument('--source-normalization', choices=['pooled', 'speaker'])
    training.add_argument('--normalization', choices=['speaker', 'source'], default='speaker')
    training.add_argument('--no-augment', dest='augment', action='store_false')
    inference = commands.add_parser('predict')
    inference.add_argument('--manifest', required=True)
    inference.add_argument('--checkpoint', required=True)
    inference.add_argument('--output', required=True)
    inference.add_argument('--split')
    inference.add_argument('--beam', type=int, default=64)
    inference.add_argument('--top-n', type=int, default=8)
    inference.add_argument('--window-seconds', type=float)
    scoring = commands.add_parser('evaluate')
    scoring.add_argument('--manifest', required=True)
    scoring.add_argument('--predictions', required=True)
    scoring.add_argument('--output', required=True)
    scoring.add_argument('--unit', choices=UNITS, default='ipa')
    args = vars(parser.parse_args())
    torch.set_num_threads(args.pop('threads'))
    command = args.pop('command')
    result = dict(labels=labels, train=train, predict=predict, evaluate=evaluate)[command](**args)
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
