"""Select known reading text for a personal calibration session."""
import argparse
from pathlib import Path

from lip3d.common import read_jsonl, save_json, sha256, write_jsonl
from lip3d.reading import select_readings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, help='Candidates with id, text, split and duration_seconds')
    parser.add_argument('--output', required=True)
    parser.add_argument('--budget-seconds', type=float, required=True)
    parser.add_argument('--prompt-overhead-seconds', type=float, default=1.0)
    parser.add_argument('--profile', choices=['english', 'grid'], default='english')
    parser.add_argument('--method', choices=['coverage', 'random'], default='coverage')
    parser.add_argument('--split', default='calibration', help='Only this candidate split may influence the plan')
    parser.add_argument('--seed', type=int, default=6143)
    args = parser.parse_args()
    rows = [row for row in read_jsonl(args.manifest) if row['split'] == args.split]
    selected, report = select_readings(rows, args.budget_seconds, args.prompt_overhead_seconds,
                                       args.profile, args.method, args.seed)
    output = Path(args.output)
    write_jsonl(output / 'manifest.jsonl', selected)
    report.update(manifest_sha256=sha256(args.manifest), candidate_split=args.split)
    save_json(output / 'selection.json', report)
    lines = [f'Personal calibration: {report["planned_seconds"]:g} seconds planned',
             f'Recordings: {report["recording_seconds"]:g} seconds; prompt allowance: {report["total_prompt_seconds"]:g} seconds.',
             'Durations are a plan. Record actual elapsed time when collecting new video.', '']
    lines.extend(f'{i}. {row["text"]} [{row["duration_seconds"]:g} seconds recording]'
                 for i, row in enumerate(selected, 1))
    (output / 'reading.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(f'{len(selected)} readings; {report["planned_seconds"]:g}/{report["budget_seconds"]:g} planned seconds; '
          f'{report["coverage"]["phonemes"]["selected"]}/{report["inventory_phonemes"]} inventory phonemes')


if __name__ == '__main__':
    main()
