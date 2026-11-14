"""Public acceptance of a timed reading session without query-answer access."""
import json

from test_public_cli import run_command, write_jsonl


def candidates():
    return [dict(id=f'person/{i}', speaker='person', split='calibration',
                 text=text, duration_seconds=duration, features=f'not-read-{i}.npz',
                 word_spans=[dict(start=0, end=duration, text=text)])
            for i, (text, duration) in enumerate([
                ('bin blue at a zero now', 2.2),
                ('place green by b five again', 3.1),
                ('set red in c nine soon', 4.2),
                ('lay white with d two please', 1.8),
            ])]


def select(manifest, output, budget='8.3', *extra, check=True):
    process = run_command('scripts/select_calibration.py', '--manifest', manifest,
                          '--output', output, '--budget-seconds', budget,
                          '--prompt-overhead-seconds', '1', '--profile', 'grid',
                          *extra, check=check)
    rows = [json.loads(line) for line in (output / 'manifest.jsonl').read_text().splitlines()] if process.returncode == 0 else []
    return process, rows


def test_reading_plan_accounts_for_each_recording_and_prompt(tmp_path):
    original = candidates()
    manifest = tmp_path / 'candidates.jsonl'
    write_jsonl(manifest, original)
    _, selected = select(manifest, tmp_path / 'plan')
    report = json.loads((tmp_path / 'plan/selection.json').read_text())
    assert selected and len({row['id'] for row in selected}) == len(selected)
    by_id = {row['id']: row for row in original}
    assert all(row == by_id[row['id']] for row in selected)
    duration = sum(row['duration_seconds'] for row in selected)
    assert report['recording_seconds'] == duration
    assert report['total_prompt_seconds'] == len(selected)
    assert report['planned_seconds'] == duration + len(selected) <= 8.3
    assert report['selected_ids'] == [row['id'] for row in selected]
    text = (tmp_path / 'plan/reading.txt').read_text()
    assert all(row['text'] in text for row in selected)
    assert 'HH' in report['unavailable_inventory_phonemes']


def test_reading_selection_ignores_query_answers_and_input_order(tmp_path):
    rows = candidates()
    one, two = tmp_path / 'one.jsonl', tmp_path / 'two.jsonl'
    write_jsonl(one, rows + [dict(id='held-out', split='test', text='heldoutanswer', duration_seconds=0)])
    write_jsonl(two, [dict(id='held-out', split='test', text='differentheldoutanswer', duration_seconds=-1)] + list(reversed(rows)))
    _, a = select(one, tmp_path / 'a')
    _, b = select(two, tmp_path / 'b')
    assert a == b
    assert all(row['id'] != 'held-out' for row in a)


def test_reading_budget_cannot_be_silently_exceeded(tmp_path):
    path = tmp_path / 'candidates.jsonl'
    write_jsonl(path, candidates())
    failed, _ = select(path, tmp_path / 'short', '1', check=False)
    assert failed.returncode != 0
    assert not (tmp_path / 'short/manifest.jsonl').exists()
    rows = candidates()
    rows[0]['duration_seconds'] = -0.5
    write_jsonl(path, rows)
    failed, _ = select(path, tmp_path / 'invalid', check=False)
    assert failed.returncode != 0
    assert not (tmp_path / 'invalid/manifest.jsonl').exists()
