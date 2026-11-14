"""Measure and export explicit interventions on a temporal pronunciation model."""
import argparse
import json
from pathlib import Path

import torch

from lip3d.weight_diagnostics import attribute, compare, edit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=1)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('compare', 'attribute'):
        command = commands.add_parser(name)
        command.add_argument('--recipient', required=True)
        command.add_argument('--donor', required=True)
        command.add_argument('--manifest', required=True)
        command.add_argument('--references', required=True)
        command.add_argument('--output', required=True)
        if name == 'attribute':
            command.add_argument('--steps', type=int, default=12)
    command = commands.add_parser('edit')
    command.add_argument('--checkpoint', required=True)
    command.add_argument('--plan', required=True)
    command.add_argument('--output', required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.command == 'edit':
        report = edit(args.checkpoint, json.loads(Path(args.plan).read_text()), args.output)
        print(json.dumps(report, ensure_ascii=False))
    else:
        kwargs = dict(recipient_path=args.recipient, donor_path=args.donor, manifest=args.manifest,
                      references=args.references, output=args.output)
        if args.command == 'attribute':
            report = attribute(**kwargs, steps=args.steps)
            print(json.dumps({key:report[key] for key in ('actual_nll_difference', 'attributed_sum', 'integration_residual')}))
        else:
            report = compare(**kwargs)
            print(json.dumps({'conditions':len(report['conditions']), 'seconds':report['seconds'], 'output':args.output}))


if __name__ == '__main__':
    main()
