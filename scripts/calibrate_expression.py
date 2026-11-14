"""Fit a bounded personal FLAME expression head using the same calibration readings."""
import argparse
from dataclasses import fields
from pathlib import Path

import torch

from lip3d.common import choose_device, read_jsonl, save_json, sha256
from lip3d.personal_expression import PersonalExpressionConfig, calibrate_expression


def main():
    defaults = PersonalExpressionConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recognizer', required=True,
                        help='A personal recognizer initialized from these same calibration readings')
    parser.add_argument('--spectre-checkpoint', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--steps', type=int, default=defaults.steps)
    parser.add_argument('--batch-size', type=int, default=defaults.batch_size)
    parser.add_argument('--head-learning-rate', type=float, default=defaults.head_learning_rate)
    parser.add_argument('--recognizer-learning-rate', type=float, default=defaults.recognizer_learning_rate)
    parser.add_argument('--limit-sd', type=float, default=defaults.limit_sd)
    parser.add_argument('--jaw-limit-radians', type=float, default=defaults.jaw_limit_radians)
    parser.add_argument('--geometry-weight', type=float, default=defaults.geometry_weight)
    parser.add_argument('--augment', action=argparse.BooleanOptionalAction, default=defaults.augment)
    parser.add_argument('--seed', type=int, default=defaults.seed)
    parser.add_argument('--budget-seconds', type=float, default=defaults.budget_seconds)
    parser.add_argument('--prompt-overhead-seconds', type=float, default=defaults.prompt_overhead_seconds)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config = PersonalExpressionConfig(**{field.name: getattr(args, field.name)
                                        for field in fields(PersonalExpressionConfig)})
    state, expression, report = calibrate_expression(
        torch.load(args.recognizer, map_location='cpu', weights_only=True), args.spectre_checkpoint,
        read_jsonl(args.manifest), config, choose_device(args.device),
        lambda value: print(value, flush=True) if value['step'] == 1 or value['step'] % 50 == 0 else None,
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    source_sha, manifest_sha = sha256(args.recognizer), sha256(args.manifest)
    for artifact in (state, expression):
        artifact.update(initialization_sha256=source_sha, manifest_sha256=manifest_sha)
    torch.save(expression, output / 'expression.pt')
    state['expression_checkpoint_sha256'] = sha256(output / 'expression.pt')
    torch.save(state, output / 'recognizer.pt')
    report.update(initialization_sha256=source_sha, manifest_sha256=manifest_sha,
                  expression_checkpoint_sha256=state['expression_checkpoint_sha256'],
                  recognizer_sha256=sha256(output / 'recognizer.pt'))
    save_json(output / 'calibration.json', report)
    print({key: report[key] for key in ('recordings', 'total_calibration_seconds', 'updates',
                                       'training_seconds', 'geometry_rms_training_std')})


if __name__ == '__main__':
    main()
