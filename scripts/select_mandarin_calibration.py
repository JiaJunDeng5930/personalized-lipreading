"""Select a budgeted Mandarin personal reading script without query references."""
import argparse
from pathlib import Path

from lip3d.common import read_jsonl, save_json, sha256, write_jsonl
from lip3d.mandarin import pronunciation
from lip3d.mandarin_reading import select_mandarin_readings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--budget-seconds', type=float, required=True)
    parser.add_argument('--prompt-overhead-seconds', type=float, default=1.0)
    parser.add_argument('--strategy', choices=['coverage', 'random'], default='coverage')
    parser.add_argument('--split', default='calibration_candidate')
    parser.add_argument('--seed', type=int, default=6143)
    parser.add_argument('--unit', choices=['ipa', 'initial_final'], default='ipa')
    args = parser.parse_args()
    rows = [row for row in read_jsonl(args.manifest) if row['split'] == args.split]
    selected, report = select_mandarin_readings(
        rows, args.budget_seconds, args.prompt_overhead_seconds, args.strategy, args.seed, args.unit)
    output = Path(args.output)
    report.update(manifest_sha256=sha256(args.manifest), candidate_split=args.split)
    write_jsonl(output / 'manifest.jsonl', selected)
    save_json(output / 'selection.json', report)
    lines = [f'中文个人校准：计划 {report["planned_seconds"]:g} 秒',
             f'视频时长 {report["recording_seconds"]:g} 秒；每段提示预留 {args.prompt_overhead_seconds:g} 秒。',
             '下列时长来自已有录像。重新朗读时，应记录实际总时长，并用实际发音校正多音字。',
             '拼音中的数字表示词典声调；它不表示三维模型已经识别出声调。', '']
    for index, row in enumerate(selected, 1):
        pinyin = ' '.join(f'{item["pinyin"]}{item["tone"]}' for item in pronunciation(row['text']))
        lines.extend([f'{index}. {row["text"]} [{row["duration_seconds"]:g} 秒]', pinyin, ''])
    (output / 'reading.txt').write_text('\n'.join(lines), encoding='utf-8')
    unit_key = 'ipa_segments' if args.unit == 'ipa' else 'initial_final_units'
    print(f'{len(selected)} readings; {report["planned_seconds"]:g}/{args.budget_seconds:g} planned seconds; '
          f'{report["coverage"][unit_key]["selected"]}/{report["inventory_units"]} {args.unit} units')


if __name__ == '__main__':
    main()
