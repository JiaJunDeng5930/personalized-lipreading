"""Calibrate pronunciation locally, then refine the same recordings in sentence context."""
import argparse
from dataclasses import replace
from pathlib import Path

import torch

from lip3d.common import choose_device, read_jsonl, save_json, sha256
from lip3d.contextual_adaptation import (
    DEFAULT_SENTENCE_CONFIG, DEFAULT_WORD_CONFIG, adapt_contextual_checkpoint,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--word-steps', type=int, default=DEFAULT_WORD_CONFIG.steps)
    parser.add_argument('--sentence-steps', type=int, default=DEFAULT_SENTENCE_CONFIG.steps)
    parser.add_argument('--word-learning-rate', type=float, default=DEFAULT_WORD_CONFIG.learning_rate)
    parser.add_argument('--sentence-learning-rate', type=float, default=DEFAULT_SENTENCE_CONFIG.learning_rate)
    parser.add_argument('--batch-size', type=int, default=DEFAULT_WORD_CONFIG.batch_size)
    parser.add_argument('--no-augment', dest='augment', action='store_false')
    parser.add_argument('--seed', type=int, default=DEFAULT_WORD_CONFIG.seed)
    parser.add_argument('--budget-seconds', type=float, default=DEFAULT_WORD_CONFIG.budget_seconds)
    parser.add_argument('--prompt-overhead-seconds', type=float, default=DEFAULT_WORD_CONFIG.prompt_overhead_seconds)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    word_config = replace(DEFAULT_WORD_CONFIG,
        steps=args.word_steps, learning_rate=args.word_learning_rate,
        batch_size=args.batch_size, augment=args.augment, seed=args.seed,
        budget_seconds=args.budget_seconds,
        prompt_overhead_seconds=args.prompt_overhead_seconds,
    )
    state, report = adapt_contextual_checkpoint(
        torch.load(args.checkpoint, map_location='cpu', weights_only=True),
        read_jsonl(args.manifest), word_config, args.sentence_steps,
        args.sentence_learning_rate, choose_device(args.device),
    )
    report.update(source_checkpoint_sha256=sha256(args.checkpoint),
                  manifest_sha256=sha256(args.manifest))
    state.update(initialization_sha256=report['source_checkpoint_sha256'],
                 manifest_sha256=report['manifest_sha256'])
    state['speaker_adaptation'].update(
        source_checkpoint_sha256=report['source_checkpoint_sha256'],
        manifest_sha256=report['manifest_sha256'],
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(state, output / 'adapted.pt')
    report['checkpoint_sha256'] = sha256(output / 'adapted.pt')
    save_json(output / 'adaptation.json', report)
    print({key: report[key] for key in (
        'recordings', 'recorded_seconds', 'total_calibration_seconds',
        'trainable_parameters', 'updates', 'training_seconds')})


if __name__ == '__main__':
    main()
