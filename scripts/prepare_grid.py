"""Create a reproducible GRID split, retaining assignments when adding videos."""
import argparse
import hashlib
from pathlib import Path

from lip3d.common import read_jsonl, save_json, sha256, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--features', required=True)
    parser.add_argument('--limit', type=int, default=192)
    parser.add_argument('--seed', type=int, default=6143)
    parser.add_argument('--preserve-splits', help='Previous JSONL with id and split; all assignments are retained')
    parser.add_argument('--test-count', type=int)
    parser.add_argument('--validation-count', type=int)
    parser.add_argument('--calibration-count', type=int)
    args = parser.parse_args()
    root = Path(args.data).resolve()
    speakers = {p.parent.name for p in root.glob('*/*.mpg')}
    annotations = {f'{p.parent.name}/{p.stem}': p for p in root.glob('alignments/*/*.align') if p.parent.name in speakers}
    retained = {r['id']: r['split'] for r in read_jsonl(args.preserve_splits)} if args.preserve_splits else {}
    # DEFENSE: expansion can point at a partial download that omits reserved evaluation clips.
    if retained.keys() - annotations.keys():
        raise ValueError(f'Missing previously assigned recordings: {sorted(retained.keys() - annotations.keys())}')
    # DEFENSE: an external split file may contain a typo that would exclude recordings from all evaluations.
    if set(retained.values()) - {'train', 'validation', 'calibration', 'test'}:
        raise ValueError('Unknown split in preserved assignments')
    # DEFENSE: a caller may request fewer recordings than the already frozen split contains.
    if args.limit < len(retained) or args.limit < 4:
        raise ValueError('--limit must contain the preserved split and at least four recordings')
    order = sorted(annotations, key=lambda key: hashlib.sha256(f'{args.seed}:{key}'.encode()).hexdigest())
    selected = set(retained)
    for key in order:
        if len(selected) >= args.limit:
            break
        selected.add(key)
    order = [key for key in order if key in selected]
    n = len(order)
    counts = {
        'test': args.test_count if args.test_count is not None else max(1, round(n * 0.09375)),
        'validation': args.validation_count if args.validation_count is not None else max(1, round(n * 0.09375)),
        'calibration': args.calibration_count if args.calibration_count is not None else max(1, round(n * 0.0625)),
    }
    # DEFENSE: impossible public split requests would silently train on the wrong population.
    if any(v < 1 for v in counts.values()) or sum(counts.values()) >= n:
        raise ValueError('Evaluation split counts must be positive and leave training recordings')
    remaining = {split: count - list(retained.values()).count(split) for split, count in counts.items()}
    # DEFENSE: reducing a held-out count must never move an existing evaluation clip into training.
    if any(v < 0 for v in remaining.values()) or sum(remaining.values()) > n - len(retained):
        raise ValueError('Requested counts conflict with the preserved split')
    rows = []
    for key in order:
        path = annotations[key]
        speaker, clip = key.split('/')
        video = root / speaker / f'{clip}.mpg'
        # DEFENSE: an interrupted archive extraction can leave alignments without their video.
        if not video.is_file():
            raise FileNotFoundError(video)
        split = retained.get(key)
        if split is None:
            split = next((s for s, count in remaining.items() if count), 'train')
            if split in remaining:
                remaining[split] -= 1
        spans = [line.split() for line in path.read_text().splitlines() if line.strip()]
        spans = [span for span in spans if span[2] not in ('sil', 'sp')]
        rows.append(dict(
            id=key, speaker=speaker, split=split,
            text=' '.join(span[2] for span in spans), video=str(video),
            features=str(Path(args.features).resolve() / f'{speaker}_{clip}.npz'),
            word_spans=[dict(start=int(s[0]) / 25000, end=int(s[1]) / 25000, text=s[2]) for s in spans],
        ))
    write_jsonl(args.output, rows)
    metadata = dict(
        seed=args.seed, total=n, selection='sha256(seed:speaker/clip), preserving previous assignments',
        preserved_manifest_sha256=sha256(args.preserve_splits) if args.preserve_splits else None,
        split_counts={s: sum(r['split'] == s for r in rows) for s in ('train', *counts)},
        speakers=sorted({r['speaker'] for r in rows}),
        domain='GRID: audible speech, fixed grammar',
    )
    save_json(str(args.output) + '.meta.json', metadata)
    print(metadata)


if __name__ == '__main__':
    main()
