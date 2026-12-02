"""Train, calibrate and export video IPA evidence."""
from __future__ import annotations

import argparse
import json

import torch

from lip3d import duration_workflow as workflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=2)
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ('train', 'adapt'):
        fit = commands.add_parser(command)
        fit.add_argument('--manifest', required=True)
        fit.add_argument('--output', required=True)
        fit.add_argument('--device', default='auto')
        fit.add_argument('--epochs', type=int, default=3)
        fit.add_argument('--steps', type=int)
        fit.add_argument('--rate', type=float, default=.001)
        fit.add_argument('--seed', type=int, default=0)
        fit.add_argument('--initialize', required=command == 'adapt')
        fit.add_argument('--budget-seconds', type=float)
        fit.add_argument('--validation')
        if command == 'train':
            fit.add_argument('--inventory')
            fit.add_argument('--timing-hints')
            fit.add_argument('--event-hints')
            fit.add_argument('--hold-context', type=float)
            fit.add_argument('--warmup-steps', type=int, default=0)
    capture = commands.add_parser('capture')
    capture.add_argument('--manifest', required=True)
    capture.add_argument('--output', required=True)
    capture.add_argument('--landmarks', required=True)
    geometry = capture.add_mutually_exclusive_group(required=True)
    geometry.add_argument('--geometry-checkpoint')
    geometry.add_argument('--appearance-only', action='store_true',
                          help='capture mouth appearance with geometry marked unavailable')
    capture.add_argument('--device', default='auto')
    capture.add_argument('--stem')
    capture.add_argument('--batch-size', type=int, default=32)
    smoothed = commands.add_parser('capture-smoothed')
    smoothed.add_argument('--manifest', required=True)
    smoothed.add_argument('--output', required=True)
    smoothed.add_argument('--landmarks', required=True, help='dlib 68-point shape predictor')
    smoothed.add_argument('--stem', required=True)
    smoothed.add_argument('--device', default='cpu')
    smoothed.add_argument('--batch-size', type=int, default=8)
    predict = commands.add_parser('predict')
    predict.add_argument('--manifest', required=True)
    predict.add_argument('--checkpoint', required=True)
    predict.add_argument('--output', required=True)
    predict.add_argument('--device', default='auto')
    predict.add_argument('--beam', type=int, default=32)
    predict.add_argument('--top', type=int, default=8)
    predict.add_argument('--block-size', type=int, default=128)
    score = commands.add_parser('score')
    score.add_argument('--path', required=True)
    target = score.add_mutually_exclusive_group(required=True)
    target.add_argument('--ipa')
    target.add_argument('--units', nargs='*')
    requests = commands.add_parser('text_requests')
    requests.add_argument('--predictions', required=True)
    requests.add_argument('--output', required=True)
    requests.add_argument('--id-map', required=True)
    context_import = commands.add_parser('context-ctc-import')
    for artifact in ('visual', 'adapter', 'stem', 'output'):
        context_import.add_argument(f'--{artifact}', required=True)
    context_import.add_argument('--ipa')
    context_import.add_argument('--blank-bias-offset', type=float, default=0.)
    context_adapt = commands.add_parser('context-ctc-adapt')
    context_predict = commands.add_parser('context-ctc-predict')
    for action in (context_adapt, context_predict):
        for artifact in ('manifest', 'checkpoint', 'output'):
            action.add_argument(f'--{artifact}', required=True)
        action.add_argument('--block-size', type=int, default=128)
    context_adapt.add_argument('--steps', type=int, default=160)
    context_adapt.add_argument('--rate', type=float, default=.0007)
    context_adapt.add_argument('--seed', type=int, default=363)
    context_predict.add_argument('--personal')
    context_predict.add_argument('--beam', type=int, default=64)
    context_predict.add_argument('--top', type=int, default=8)
    component_import = commands.add_parser('component-import')
    for artifact in ('backbone', 'adapter', 'tokens', 'stem', 'output'):
        component_import.add_argument(f'--{artifact}', required=True)
    component_import.add_argument('--known', help='Known-reading manifest for an already personal adapter')
    component_adapt = commands.add_parser('component-adapt')
    component_predict = commands.add_parser('component-predict')
    component_score = commands.add_parser('component-score')
    independent_import = commands.add_parser('cnvsrc-import', help='import the independent Mandarin visual encoder')
    for artifact in ('weights', 'tokens', 'inventory', 'stem', 'output'):
        independent_import.add_argument(f'--{artifact}', required=True)
    independent_encode = commands.add_parser('cnvsrc-encode', help='encode captured CNVSRC mouth observations')
    independent_adapt = commands.add_parser('cnvsrc-adapt', help='adapt the independent IPA readout to known readings')
    for action in (independent_encode, independent_adapt):
        for artifact in ('manifest', 'model', 'output'):
            action.add_argument(f'--{artifact}', required=True)
    independent_encode.add_argument('--block-size', type=int, default=128)
    independent_adapt.add_argument('--steps', type=int, default=80)
    for action in (component_adapt, component_predict, component_score):
        action.add_argument('--backbone', required=True)
        action.add_argument('--model', required=True)
    for action in (component_adapt, component_predict):
        action.add_argument('--manifest', required=True)
        action.add_argument('--output', required=True)
        action.add_argument('--block-size', type=int, default=128)
    component_adapt.add_argument('--steps', type=int, default=80)
    component_adapt.add_argument('--rate', type=float, default=.0001)
    component_adapt.add_argument('--seed', type=int, default=271)
    for action in (component_predict, component_score):
        action.add_argument('--personal')
        action.add_argument('--cnvsrc-model', help='imported independent IPA readout')
        action.add_argument('--cnvsrc-personal', help='personal parameters for that independent readout')
    component_predict.add_argument('--beam', type=int, default=8)
    component_predict.add_argument('--top', type=int, default=8)
    component_predict.add_argument('--alternate-manifest', help='second visual observations of the same recordings')
    component_predict.add_argument('--cnvsrc-manifest', help='independently encoded views of the same recordings')
    component_predict.add_argument('--calibration-readings',
                                   help='pool shared and personal predictions using syllable counts in these known readings')
    component_score.add_argument('--posterior', required=True)
    component_score.add_argument('--units', nargs='*', required=True)
    syllable_adapt = commands.add_parser('syllable-adapt')
    syllable_predict = commands.add_parser('syllable-predict')
    syllable_score = commands.add_parser('syllable-score')
    for action in (syllable_adapt, syllable_predict, syllable_score):
        action.add_argument('--visual', required=True)
        action.add_argument('--decoder', required=True)
    for action in (syllable_adapt, syllable_predict):
        action.add_argument('--manifest', required=True)
        action.add_argument('--output', required=True)
        action.add_argument('--block-size', type=int, default=128)
    for action in (syllable_predict, syllable_score):
        action.add_argument('--personal')
        action.add_argument('--segmentation-batch', type=int, default=4)
    syllable_adapt.add_argument('--steps', type=int, default=80)
    syllable_adapt.add_argument('--rate', type=float, default=.0003)
    syllable_adapt.add_argument('--seed', type=int, default=659)
    syllable_predict.add_argument('--beam', type=int, default=8)
    syllable_predict.add_argument('--top', type=int, default=8)
    syllable_score.add_argument('--posterior', required=True)
    syllable_score.add_argument('--units', nargs='*', required=True)
    args = vars(parser.parse_args())
    command = args.pop('command')
    torch.set_num_threads(args.pop('threads'))
    if command in ('train', 'adapt'):
        result = workflow.train(**args, personal=command == 'adapt')
    elif command == 'capture':
        from lip3d.duration_observations import capture_manifest
        args.pop('appearance_only')
        result = capture_manifest(**args)
    elif command == 'capture-smoothed':
        from lip3d.smoothed_appearance import capture as capture_smoothed
        result = capture_smoothed(**args)
    elif command.startswith('context-ctc-'):
        from lip3d import visual_ctc_workflow
        operation = command.removeprefix('context-ctc-')
        if operation == 'import':
            operation = 'import_checkpoint'
        result = getattr(visual_ctc_workflow, operation)(**args)
    elif command == 'component-adapt':
        from lip3d.ipa_component_adaptation import adapt
        result = adapt(**args)
    elif command == 'cnvsrc-import':
        from lip3d.cnvsrc_ipa_weights import import_checkpoint
        result = import_checkpoint(**args)
    elif command in ('cnvsrc-encode', 'cnvsrc-adapt'):
        from lip3d import cnvsrc_ipa
        result = getattr(cnvsrc_ipa, command.removeprefix('cnvsrc-'))(**args)
    elif command.startswith('component-'):
        from lip3d import ipa_component_workflow
        operation = command.removeprefix('component-')
        result = getattr(ipa_component_workflow, 'import_checkpoint' if operation == 'import' else operation)(**args)
    elif command.startswith('syllable-'):
        from lip3d import ipa_syllable_workflow
        result = getattr(ipa_syllable_workflow, command.removeprefix('syllable-'))(**args)
    else:
        result = getattr(workflow, command)(**args)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
