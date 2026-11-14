"""Train on FLAME motion only; never expose validation/test boundaries to the model."""
import argparse, json, time
from pathlib import Path
from dataclasses import asdict
import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler
from lip3d.common import read_jsonl, save_json, seed_all, sha256, choose_device
from lip3d.data import fit_statistics, MotionDataset, collate
from lip3d.model import ModelConfig, MotionCTC
from lip3d.phones import PHONE_SYMBOLS, CHAR_SYMBOLS, encode_target
from lip3d.ctc import collapse
from lip3d.metrics import corpus_metric, evaluate_texts

class LengthBatches(Sampler):

    def __init__(self, dataset, size, seed):
        self.dataset = dataset
        self.size = size
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return (len(self.dataset) + self.size - 1) // self.size

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        order = sorted(range(len(self.dataset)), key=lambda i: len(self.dataset.items[i][1]) + rng.uniform(-2, 2))
        batches = [order[i:i + self.size] for i in range(0, len(order), self.size)]
        rng.shuffle(batches)
        yield from batches

def ctc_loss(logits, y, lens, ylens):
    lp = logits.float().log_softmax(-1).transpose(0, 1)
    if logits.device.type == 'mps':
        lp = lp.cpu()
        y = y.cpu()
    return torch.nn.functional.ctc_loss(lp, y, lens.cpu(), ylens.cpu(), blank=0, reduction='sum', zero_infinity=False)

def evaluate(model, loader, device, target, symbols, profile):
    model.eval()
    pairs = []
    refs = {}
    preds = {}
    total = 0.0
    tokens = 0
    with torch.inference_mode():
        for rows, x, lens, y, ylens in loader:
            logits = model(x.to(device), lens.to(device))
            loss = ctc_loss(logits, y.to(device), lens, ylens)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite validation loss')
            total += loss.item()
            tokens += ylens.sum().item()
            paths = logits.argmax(-1).cpu().tolist()
            for i, row in enumerate(rows):
                hyp = list(collapse(paths[i][:lens[i]]))
                ref = encode_target(row['text'], target, profile)
                pairs.append((ref, hyp))
                refs[row['id']] = row['text']
                if target == 'character':
                    preds[row['id']] = ''.join((symbols[t] for t in hyp))
    result = dict(token_error=corpus_metric(pairs), ctc_nll_per_target=total / tokens)
    if target == 'character':
        result['text'] = evaluate_texts(refs, preds)
    return result

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--target', choices=['phoneme', 'character'], default='phoneme')
    p.add_argument('--profile', choices=['english', 'grid'], default='english')
    p.add_argument('--epochs', type=int, default=180)
    p.add_argument('--patience', type=int, default=50)
    p.add_argument('--min-epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=24)
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--layers', type=int, default=2)
    p.add_argument('--dropout', type=float, default=0.1)
    p.add_argument('--lr', type=float, default=0.002)
    p.add_argument('--seed', type=int, default=6143)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--device', default='auto')
    p.add_argument('--word-aux', action='store_true')
    p.add_argument('--frame-rate', type=float, default=25.0, help='Resample motion using timestamps before training and inference')
    p.add_argument('--speed-jitter', type=float, default=0.1, help='Uniform fractional speed perturbation during training')
    p.add_argument('--time-mask', type=int, default=2, help='Maximum masked frames during training')
    p.add_argument('--no-deltas', action='store_true')
    p.add_argument('--no-augment', action='store_true')
    p.add_argument('--initialize')
    a = p.parse_args()
    # DEFENSE: these public numeric arguments determine interpolation and random-sampling bounds.
    if not np.isfinite(a.frame_rate) or a.frame_rate <= 0 or not 0 <= a.speed_jitter < 1 or a.time_mask < 0:
        p.error('frame-rate must be positive; speed-jitter in [0,1); time-mask nonnegative')
    seed_all(a.seed)
    torch.set_num_threads(a.threads)
    device = choose_device(a.device)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(a.manifest)
    train = [r for r in rows if r['split'] == 'train']
    val = [r for r in rows if r['split'] == 'validation']
    if not train or not val:
        raise ValueError('Nonempty train and validation required')
    symbols = PHONE_SYMBOLS if a.target == 'phoneme' else CHAR_SYMBOLS
    cfg = ModelConfig(53 if a.no_deltas else 106, a.width, a.hidden, a.layers, a.dropout, len(symbols))
    model = MotionCTC(cfg).to(device)
    initialization_sha256 = None
    expression_checkpoint_sha256 = None
    if a.initialize:
        prev = torch.load(a.initialize, map_location='cpu', weights_only=True)
        # DEFENSE: reusing weights with different labels, timing, or input transforms changes their meaning.
        if prev['symbols'] != symbols or prev['config'] != asdict(cfg) or prev['target'] != a.target or prev['profile'] != a.profile or prev['with_deltas'] != (not a.no_deltas) or prev.get('frame_rate', 25.0) != a.frame_rate:
            raise ValueError('Initialization mismatch')
        model.load_state_dict(prev['model'], strict=True)
        stats = {k: v.numpy() if isinstance(v, torch.Tensor) else v for k, v in prev['stats'].items()}
        initialization_sha256 = sha256(a.initialize)
        expression_checkpoint_sha256 = prev.get('expression_checkpoint_sha256')
    else:
        stats = fit_statistics(train, a.frame_rate)
    ds = MotionDataset(train, stats, a.target, a.profile, not a.no_augment, not a.no_deltas, a.word_aux, a.frame_rate, a.speed_jitter, a.time_mask, expression_checkpoint_sha256)
    vs = MotionDataset(val, stats, a.target, a.profile, False, not a.no_deltas, frame_rate=a.frame_rate, expression_checkpoint_sha256=expression_checkpoint_sha256)
    loader = DataLoader(ds, batch_sampler=LengthBatches(ds, a.batch_size, a.seed), collate_fn=collate, num_workers=0)
    vl = DataLoader(vs, batch_size=a.batch_size, collate_fn=collate, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', patience=12, factor=0.6, min_lr=1e-05)
    manifest_sha256 = sha256(a.manifest)
    train_ids = [r['id'] for r in train]
    validation_ids = [r['id'] for r in val]
    save_json(out / 'run.json', dict(arguments=vars(a), model_config=asdict(cfg), manifest_sha256=manifest_sha256, initialization_sha256=initialization_sha256, normalization='preserved from initialization' if a.initialize else 'fitted on training data', train_ids=train_ids, validation_ids=validation_ids, training_sequences=len(ds), parameters=sum((p.numel() for p in model.parameters())), input='FLAME expression50+jaw3, optional differences, NO video/audio/text/file-name input', device=device))

    def checkpoint(epoch, validation):
        state = dict(schema='lip3d.motion-ctc.v1', model=model.state_dict(), config=asdict(cfg), symbols=symbols, target=a.target, profile=a.profile, with_deltas=not a.no_deltas, frame_rate=a.frame_rate, stats={k: torch.tensor(v) if isinstance(v, np.ndarray) else v for k, v in stats.items()}, epoch=epoch, validation=validation, manifest_sha256=manifest_sha256, initialization_sha256=initialization_sha256, train_ids=train_ids, validation_ids=validation_ids)
        if expression_checkpoint_sha256 is not None:
            state['expression_checkpoint_sha256'] = expression_checkpoint_sha256
        return state

    initial = evaluate(model, vl, device, a.target, symbols, a.profile)
    save_json(out / 'initial_validation.json', initial)
    best = initial['token_error']['error_rate'] if a.target == 'phoneme' else initial['text']['WER']['error_rate']
    best_nll = initial['ctc_nll_per_target']
    best_epoch = 0
    state = checkpoint(0, initial)
    torch.save(state, out / 'best.pt')
    save_json(out / 'best_validation.json', dict(epoch=0, **initial))
    print(json.dumps(dict(epoch=0, val_score=best, initialized=bool(a.initialize))), flush=True)
    start = time.time()
    epoch = 0
    for epoch in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        tokens = 0
        for _, x, lens, y, ylens in loader:
            opt.zero_grad(set_to_none=True)
            logits = model(x.to(device), lens.to(device))
            loss = ctc_loss(logits, y.to(device), lens, ylens) / ylens.sum().item()
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite CTC loss at epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * ylens.sum().item()
            tokens += ylens.sum().item()
        ev = evaluate(model, vl, device, a.target, symbols, a.profile)
        score = ev['token_error']['error_rate'] if a.target == 'phoneme' else ev['text']['WER']['error_rate']
        scheduler.step(ev['ctc_nll_per_target'])
        record = dict(epoch=epoch, train_nll_per_target=total / tokens, validation=ev, learning_rate=opt.param_groups[0]['lr'], seconds=time.time() - start)
        with (out / 'epochs.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        state = checkpoint(epoch, ev)
        if (score, ev['ctc_nll_per_target']) < (best, best_nll):
            best = score
            best_nll = ev['ctc_nll_per_target']
            best_epoch = epoch
            torch.save(state, out / 'best.pt')
            save_json(out / 'best_validation.json', dict(epoch=epoch, **ev))
        if epoch % 10 == 0 or epoch == 1:
            print(json.dumps(dict(epoch=epoch, train_loss=total / tokens, val_score=score, best=best, best_epoch=best_epoch, seconds=round(time.time() - start, 1))), flush=True)
        if epoch >= a.min_epochs and epoch - best_epoch >= a.patience:
            break
    torch.save(state, out / 'last.pt')
    save_json(out / 'finished.json', dict(best_epoch=best_epoch, best_score=best, epochs=epoch, seconds=time.time() - start))
if __name__ == '__main__':
    main()
