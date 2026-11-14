"""Jointly train a bounded SPECTRE expression head and a motion CTC recognizer."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from lip3d.common import choose_device, read_jsonl, save_json, seed_all, sha256
from lip3d.ctc import collapse
from lip3d.inference import MotionRecognizer
from lip3d.joint import (BoundedExpressionHead, apply_expression_adapter, expression_checkpoint,
                         load_expression_encoder, load_cached, forward_batch)
from lip3d.metrics import corpus_metric


def evaluate(items, expression_encoder, model, stats, with_deltas, device, batch_size):
    model.eval()
    pairs = []
    total_nll = 0.0
    total_targets = 0
    delta_square = 0.0
    jaw_square = 0.0
    frames = 0
    with torch.no_grad():
        for offset in range(0, len(items), batch_size):
            batch = items[offset:offset + batch_size]
            logits, loss, count, lengths, raw = forward_batch(batch, expression_encoder, model, stats, with_deltas, device)
            paths = logits.argmax(-1).cpu().tolist()
            for i, item in enumerate(batch):
                pairs.append((item[4].tolist(), list(collapse(paths[i][:lengths[i]]))))
            reference = torch.cat([item[3] for item in batch]).to(device)
            difference = raw - reference
            delta_square += ((difference / torch.as_tensor(stats['std'], device=device)) ** 2).sum().item()
            jaw_square += difference[:, 50:].square().sum().item()
            frames += len(raw)
            total_nll += loss.item()
            total_targets += count
    return dict(
        token_error=corpus_metric(pairs), ctc_nll_per_target=total_nll / total_targets,
        geometry_delta_rms_training_std=math.sqrt(delta_square / (frames * 53)),
        jaw_delta_rms_degrees=math.degrees(math.sqrt(jaw_square / (frames * 3))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--spectre-checkpoint', required=True)
    parser.add_argument('--initialize', required=True, help='An existing motion recognizer checkpoint')
    parser.add_argument('--initialize-expression', help='Initial expression head; must match an already paired recognizer')
    parser.add_argument('--output', required=True)
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--min-epochs', type=int, default=20)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--lr', type=float, default=0.0, help='Recognizer learning rate; zero freezes it while adapting the expression head')
    parser.add_argument('--head-lr', type=float, default=0.00001)
    parser.add_argument('--augment', action=argparse.BooleanOptionalAction, default=True,
                        help='Use the motion recognizer\'s shared speed, noise, and masking augmentation')
    parser.add_argument('--limit-sd', type=float, default=0.25, help='New-head change limit in training standard deviations')
    parser.add_argument('--jaw-limit-radians', type=float, default=0.01, help='Additional limit when creating a new jaw head')
    parser.add_argument('--seed', type=int, default=6143)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    # DEFENSE: public geometry limits enter a division and must be positive and finite.
    if not math.isfinite(args.limit_sd) or args.limit_sd <= 0 or not math.isfinite(args.jaw_limit_radians) or args.jaw_limit_radians <= 0:
        parser.error('Geometry limits must be finite and positive')
    seed_all(args.seed)
    torch.set_num_threads(args.threads)
    device = choose_device(args.device)
    rows = read_jsonl(args.manifest)
    train_rows = [row for row in rows if row['split'] == 'train']
    val_rows = [row for row in rows if row['split'] == 'validation']
    # DEFENSE: empty training/evaluation sets cannot support selecting a trained model.
    if not train_rows or not val_rows:
        raise ValueError('Nonempty training and validation required')
    recognizer = MotionRecognizer(args.initialize, device)
    # DEFENSE: the public initialization argument can name a character model or different time base.
    if recognizer.state['target'] != 'phoneme' or recognizer.frame_rate != 25.0:
        raise ValueError('Joint training requires a 25 Hz phoneme recognizer')
    upstream_sha = sha256(args.spectre_checkpoint)
    encoder = load_expression_encoder(args.spectre_checkpoint)
    train = load_cached(train_rows, encoder, recognizer.state['profile'], upstream_sha)
    validation = load_cached(val_rows, encoder, recognizer.state['profile'], upstream_sha)
    stats = recognizer.stats
    limits = torch.as_tensor(stats['std']) * args.limit_sd
    limits[50:] = limits[50:].clamp(max=args.jaw_limit_radians)
    expected_adapter = recognizer.state.get('expression_checkpoint_sha256')
    initialize_sha = sha256(args.initialize)
    initialize_expression_sha = sha256(args.initialize_expression) if args.initialize_expression else None
    # DEFENSE: continuing an already paired recognizer requires its matching first stage.
    if expected_adapter is not None and expected_adapter != initialize_expression_sha:
        raise ValueError('Initialization requires the expression head paired with the recognizer')
    if args.initialize_expression:
        previous = torch.load(args.initialize_expression, map_location='cpu', weights_only=True)
        # DEFENSE: an explicitly selected head may belong to different frozen SPECTRE weights.
        if previous['spectre_sha256'] != upstream_sha:
            raise ValueError('Initialization expression/SPECTRE checkpoint mismatch')
        head = apply_expression_adapter(encoder, previous)
    else:
        head = BoundedExpressionHead(encoder.layers[0], limits)
        encoder.layers = torch.nn.Sequential(head)
    encoder.to(device)
    recognizer.model.requires_grad_(args.lr > 0)
    optimizer = torch.optim.AdamW([
        {'params': recognizer.model.parameters(), 'lr': args.lr},
        {'params': head.delta.parameters(), 'lr': args.head_lr},
    ], weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=6, factor=0.6, min_lr=1e-6)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with_deltas = recognizer.state['with_deltas']
    save_json(out / 'run.json', dict(
        arguments=vars(args), train_ids=[row['id'] for row in train_rows], validation_ids=[row['id'] for row in val_rows],
        manifest_sha256=sha256(args.manifest), initialize_sha256=initialize_sha,
        initialize_expression_sha256=initialize_expression_sha, spectre_sha256=upstream_sha,
        trainable_expression_parameters=sum(p.numel() for p in head.delta.parameters()),
        geometry='Fixed FLAME basis with bounded coefficient changes; no spatial-feature bypass',
    ))
    started = time.monotonic()

    def save_checkpoint(epoch, metrics, prefix='best'):
        expression_path = out / f'{prefix}_expression.pt'
        torch.save(expression_checkpoint(head, upstream_sha, dict(epoch=epoch, validation=metrics)), expression_path)
        state = dict(recognizer.state)
        state.update(
            model={key: value.detach().cpu().clone() for key, value in recognizer.model.state_dict().items()},
            expression_checkpoint_sha256=sha256(expression_path), frame_rate=25.0,
            epoch=epoch, validation=metrics, manifest_sha256=sha256(args.manifest),
            initialization_sha256=initialize_sha, expression_initialization_sha256=initialize_expression_sha,
            train_ids=[row['id'] for row in train_rows], validation_ids=[row['id'] for row in val_rows],
        )
        torch.save(state, out / f'{prefix}.pt')
        save_json(out / f'{prefix}_validation.json', dict(epoch=epoch, **metrics))

    metrics = evaluate(validation, encoder, recognizer.model, stats, with_deltas, device, args.batch_size)
    best = (metrics['token_error']['error_rate'], metrics['ctc_nll_per_target'])
    best_epoch = 0
    save_checkpoint(0, metrics)
    save_json(out / 'initial_validation.json', metrics)
    print(json.dumps(dict(epoch=0, validation=metrics)), flush=True)
    epoch = 0
    for epoch in range(1, args.epochs + 1):
        recognizer.model.train(args.lr > 0)
        order = np.random.default_rng(args.seed + epoch).permutation(len(train))
        total = tokens = 0
        for offset in range(0, len(order), args.batch_size):
            batch = [train[i] for i in order[offset:offset + args.batch_size]]
            optimizer.zero_grad(set_to_none=True)
            _, loss, count, _, _ = forward_batch(batch, encoder, recognizer.model, stats, with_deltas, device, args.augment)
            objective = loss / count
            # DEFENSE: invalid CTC alignments or optimization divergence must stop, not publish a model.
            if not torch.isfinite(objective):
                raise ValueError(f'Nonfinite joint CTC loss at epoch {epoch}')
            objective.backward()
            torch.nn.utils.clip_grad_norm_(list(recognizer.model.parameters()) + list(head.delta.parameters()), 5.0)
            optimizer.step()
            total += loss.item()
            tokens += count
        metrics = evaluate(validation, encoder, recognizer.model, stats, with_deltas, device, args.batch_size)
        score = (metrics['token_error']['error_rate'], metrics['ctc_nll_per_target'])
        scheduler.step(metrics['ctc_nll_per_target'])
        record = dict(epoch=epoch, train_nll_per_target=total / tokens, validation=metrics, seconds=time.monotonic() - started)
        with (out / 'epochs.jsonl').open('a') as log:
            log.write(json.dumps(record) + '\n')
        if score < best:
            best, best_epoch = score, epoch
            save_checkpoint(epoch, metrics)
        if epoch == 1 or epoch % 5 == 0:
            print(json.dumps(dict(epoch=epoch, validation=metrics, best_epoch=best_epoch, seconds=record['seconds'])), flush=True)
        if epoch >= args.min_epochs and epoch - best_epoch >= args.patience:
            break
    save_checkpoint(epoch, metrics, 'last')
    save_json(out / 'finished.json', dict(epochs=epoch, best_epoch=best_epoch, best_score=best[0], seconds=time.monotonic() - started))


if __name__ == '__main__':
    main()
