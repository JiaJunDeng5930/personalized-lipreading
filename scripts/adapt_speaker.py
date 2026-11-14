"""Calibrate a phoneme recognizer using only one speaker's reading recordings."""
import argparse
from dataclasses import fields
from pathlib import Path

import torch

from lip3d.adaptation import AdaptationConfig, adapt_checkpoint
from lip3d.common import choose_device, read_jsonl, save_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--steps', type=int, default=120)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--normalization', choices=['speaker', 'source'], default='speaker')
    parser.add_argument('--trainable', choices=['all', 'input'], default='all')
    parser.add_argument('--prior-strength', type=float, default=0.0)
    parser.add_argument('--no-augment', dest='augment', action='store_false')
    parser.add_argument('--word-aux', action='store_true')
    parser.add_argument('--seed', type=int, default=6143)
    parser.add_argument('--budget-seconds', type=float, default=300)
    parser.add_argument('--prompt-overhead-seconds', type=float, default=1)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config = AdaptationConfig(**{field.name: getattr(args, field.name) for field in fields(AdaptationConfig)})
    state, report = adapt_checkpoint(torch.load(args.checkpoint, map_location='cpu', weights_only=True),
                                     read_jsonl(args.manifest), config, choose_device(args.device))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report.update(source_checkpoint_sha256=sha256(args.checkpoint), manifest_sha256=sha256(args.manifest))
    state.update(initialization_sha256=report['source_checkpoint_sha256'],
                 manifest_sha256=report['manifest_sha256'])
    state['speaker_adaptation'].update(source_checkpoint_sha256=report['source_checkpoint_sha256'],
                                       manifest_sha256=report['manifest_sha256'])
    torch.save(state, output / 'adapted.pt')
    report['checkpoint_sha256'] = sha256(output / 'adapted.pt')
    save_json(output / 'adaptation.json', report)
    print({key: report[key] for key in ('recordings', 'recorded_seconds', 'total_calibration_seconds',
                                       'trainable_parameters', 'updates', 'training_seconds')})


if __name__ == '__main__':
    main()
