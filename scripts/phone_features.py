"""Inspect feature-composed IPA evidence and make explicit local weight interventions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from lip3d.articulatory_model import feature_codebook
from lip3d.common import read_jsonl, save_json, sha256
from lip3d.ctc import align_to_base
from lip3d.data import features
from lip3d.mandarin import text_tokens
from lip3d.mandarin_temporal import build_mandarin_model
from lip3d.mandarin_training import load_observation
from lip3d.phone_units import phone_symbols


def load_model(checkpoint):
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    # DEFENSE: the public intervention command can be given any checkpoint;
    # feature row indices only have meaning for this exact IPA architecture.
    if (state['architecture'] != 'articulatory' or state['unit'] != 'ipa'
            or state['symbols'] != phone_symbols()):
        raise ValueError('Expected an articulatory IPA checkpoint')
    model = build_mandarin_model('articulatory', state['config'])
    # DEFENSE: a changed dependency or inventory could preserve matrix shapes
    # while changing the phonetic meaning of already trained output rows.
    if not torch.equal(state['model']['head.design'], model.head.design):
        raise ValueError('Checkpoint feature codebook differs from the installed inventory')
    model.load_state_dict(state['model'], strict=True)
    model.eval()
    return state, model


def inventory(output):
    codebook = feature_codebook()
    save_json(output, codebook)
    return dict(phones=len(codebook['phones']), identifiable_factors=codebook['rank'],
                dependent=codebook['dependent'], constant=codebook['constant'])


@torch.inference_mode()
def explain(checkpoint, manifest, positive, negative, output):
    state, model = load_model(checkpoint)
    codebook = feature_codebook()
    positive_index, negative_index = (codebook['phones'].index(phone)
                                       for phone in (positive, negative))
    stats = {k: value.numpy() if isinstance(value, torch.Tensor) else value
             for k, value in state['stats'].items()}
    output = Path(output)
    (output / 'traces').mkdir(parents=True, exist_ok=True)
    records = []
    for row in read_jsonl(manifest):
        raw, times, geometry = load_observation(row)
        # DEFENSE: query caches may come from a different face reconstructor,
        # whose coordinates do not share the checkpoint's learned meaning.
        if geometry != state['geometry_identity']:
            raise ValueError(f'Geometry mismatch: {row["id"]}')
        inputs = torch.from_numpy(features(raw, stats))[None]
        hidden = model.encode(inputs, torch.tensor([len(raw)]))
        logits = model.head(hidden)[0]
        contributions = model.head.pair_contributions(hidden, positive_index, negative_index)[0]
        observed_margin = logits[:, positive_index + 1] - logits[:, negative_index + 1]
        residual = contributions.sum(-1) - observed_margin
        filename = hashlib.sha256(row['id'].encode()).hexdigest()[:16] + '.npz'
        np.savez_compressed(output / 'traces' / filename, timestamps=times,
            contributions=contributions.numpy(), margin=observed_margin.numpy(),
            factor_scores=model.head.factors(hidden)[0].numpy(),
            log_probs=logits.numpy(), symbols=np.asarray(state['symbols']))
        records.append(dict(id=row['id'], frames=len(raw),
            max_decomposition_residual=float(residual.abs().max()),
            mean_margin=float(observed_margin.mean()),
            mean_absolute_contributions=contributions.abs().mean(0).tolist(),
            trace='traces/' + filename))
    report = dict(positive=positive, negative=negative, factors=codebook['factors'],
        head_weight='head.factors.weight', head_bias='head.factors.bias',
        scope='Exact per-frame nonblank log odds, before CTC sequence marginalization; '
              'phonological score coordinates are not measurements of hidden articulators',
        checkpoint_sha256=sha256(checkpoint), manifest_sha256=sha256(manifest), records=records)
    save_json(output / 'report.json', report)
    return dict(records=len(records), positive=positive, negative=negative,
                max_decomposition_residual=max(r['max_decomposition_residual'] for r in records))


def edit(checkpoint, feature, value, scale, bias_delta, output):
    state, model = load_model(checkpoint)
    # DEFENSE: external numeric edit arguments must not persist NaN or infinity.
    if not np.isfinite([scale, bias_delta]).all():
        raise ValueError('Finite scale and bias delta required')
    rows = [index for index, factor in enumerate(feature_codebook()['factors'])
            if factor['feature'] == feature and (value is None or factor['value'] == value)]
    # DEFENSE: constant or eliminated dependent feature states have no independent
    # weight row, so accepting such an edit would falsely report a causal change.
    if not rows:
        raise ValueError('Feature state has no independent output row; inspect inventory')
    with torch.no_grad():
        model.head.factors.weight[rows] *= scale
        model.head.factors.bias[rows] = model.head.factors.bias[rows] * scale + bias_delta
    intervention = dict(feature=feature, value=value, rows=rows, scale=scale,
                        bias_delta=bias_delta, parent_sha256=sha256(checkpoint),
                        scalar_count=len(rows) * (state['config']['width'] + 1))
    state['model'] = model.state_dict()
    state['feature_interventions'] = state.get('feature_interventions', []) + [intervention]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output)
    report = dict(intervention, checkpoint_sha256=sha256(output))
    save_json(output.with_suffix('.json'), report)
    return report


def confusions(manifest, predictions, output):
    references = read_jsonl(manifest)
    inferred = {row['id']: row for row in read_jsonl(predictions)}
    # DEFENSE: differently scoped external predictions would corrupt the same
    # announced reference denominator used by the public evaluation command.
    if set(inferred) - {row['id'] for row in references}:
        raise ValueError('Unexpected prediction IDs')
    substitutions, deletions, insertions = Counter(), Counter(), Counter()
    for row in references:
        expected = text_tokens(row['text'], 'ipa')
        actual = inferred.get(row['id'], {}).get('greedy_tokens', [])
        aligned, before = align_to_base(expected, actual)
        for index, phone in enumerate(expected):
            predicted = aligned[index]
            if predicted is None:
                deletions[phone] += 1
            elif predicted != phone:
                substitutions[phone, predicted] += 1
        for phones in before.values():
            insertions.update(phones)
    codebook = feature_codebook()
    design = np.asarray(codebook['design'])
    pairs = []
    for (reference, predicted), count in substitutions.most_common():
        difference = design[codebook['phones'].index(reference)] - design[codebook['phones'].index(predicted)]
        pairs.append(dict(reference=reference, predicted=predicted, count=count,
            contrast=[dict(codebook['factors'][index], coefficient=float(delta))
                      for index, delta in enumerate(difference) if delta]))
    report = dict(substitutions=pairs, deletions=dict(deletions.most_common()),
        insertions=dict(insertions.most_common()), manifest_sha256=sha256(manifest),
        predictions_sha256=sha256(predictions),
        interpretation='Greedy CTC edit alignment; a descriptive error grouping, '
                       'not evidence that any particular factor caused an error')
    save_json(output, report)
    return dict(substitutions=sum(substitutions.values()), deletions=sum(deletions.values()),
                insertions=sum(insertions.values()), most_common_substitutions=pairs[:5])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=1)
    commands = parser.add_subparsers(dest='command', required=True)
    table = commands.add_parser('inventory')
    table.add_argument('--output', required=True)
    trace = commands.add_parser('explain')
    trace.add_argument('--checkpoint', required=True)
    trace.add_argument('--manifest', required=True)
    trace.add_argument('--positive', required=True)
    trace.add_argument('--negative', required=True)
    trace.add_argument('--output', required=True)
    intervention = commands.add_parser('edit')
    intervention.add_argument('--checkpoint', required=True)
    intervention.add_argument('--feature', required=True)
    intervention.add_argument('--value', type=int, choices=[-1, 0, 1])
    intervention.add_argument('--scale', type=float, default=1.)
    intervention.add_argument('--bias-delta', type=float, default=0.)
    intervention.add_argument('--output', required=True)
    errors = commands.add_parser('confusions')
    errors.add_argument('--manifest', required=True)
    errors.add_argument('--predictions', required=True)
    errors.add_argument('--output', required=True)
    args = vars(parser.parse_args())
    torch.set_num_threads(args.pop('threads'))
    command = args.pop('command')
    print(json.dumps(dict(inventory=inventory, explain=explain, edit=edit,
                         confusions=confusions)[command](**args), ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
