"""Reading selection is checked only through its public process boundary."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


PROJECT = Path(os.environ.get("LIP3D_MANDARIN_READING_PROJECT",
                              os.environ.get("LIP3D_MANDARIN_PROJECT", Path(__file__).resolve().parents[1])))


def invoke(manifest, output, strategy, budget, success=True):
    env = dict(os.environ, PYTHONPATH=str(PROJECT / "src"),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run([
        sys.executable, str(PROJECT / "scripts/select_mandarin_calibration.py"),
        "--manifest", str(manifest), "--output", str(output),
        "--budget-seconds", str(budget), "--strategy", strategy, "--seed", "6143",
    ], env=env, cwd=PROJECT, text=True, capture_output=True, timeout=30)
    assert (result.returncode == 0) is success, result.stdout + result.stderr
    if success:
        return ([json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()],
                json.loads((output / "selection.json").read_text()))


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return path


def candidates():
    return [dict(id=f"reading-{index}", speaker="reader", split="calibration_candidate",
                 text=text, duration_seconds=duration, video=f"recorded-{index}.mp4")
            for index, (text, duration) in enumerate([
                ("妈妈买米", 2.0), ("女儿去学校", 3.0), ("重庆音乐很好听", 4.0),
                ("今天下雨", 2.5), ("请把窗户打开", 5.0),
            ])]


@pytest.mark.parametrize("strategy", ["coverage", "random"])
def test_selection_respects_reading_budget_and_ignores_queries(tmp_path, strategy):
    rows = candidates()
    manifest = write_rows(tmp_path / "candidates.jsonl", rows)
    selected, report = invoke(manifest, tmp_path / "first", strategy, 10.0)
    repeated, repeated_report = invoke(manifest, tmp_path / "repeat", strategy, 10.0)
    assert selected == repeated
    assert report["selected_ids"] == repeated_report["selected_ids"]
    original = {row["id"]: row for row in rows}
    assert selected and len({row["id"] for row in selected}) == len(selected)
    for row in selected:
        assert row["split"] == "calibration"
        assert {key: value for key, value in row.items() if key != "split"} == {
            key: value for key, value in original[row["id"]].items() if key != "split"
        }
    recording = sum(row["duration_seconds"] for row in selected)
    assert recording + len(selected) <= 10.0
    assert report["recording_seconds"] == pytest.approx(recording)
    assert report["total_prompt_seconds"] == pytest.approx(len(selected))
    assert report["planned_seconds"] == pytest.approx(recording + len(selected))
    assert report["candidate_count"] == len(rows)
    assert report["selected_count"] == len(selected)
    reading_text = (tmp_path / "first/reading.txt").read_text()
    for row in selected:
        assert row["text"] in reading_text

    hostile = write_rows(tmp_path / "with_query.jsonl", [
        *rows, dict(id="unreadable-query", speaker="another-person", split="query",
                    text="UNSUPPORTED_123_☃", duration_seconds=-999, video="missing.mp4"),
    ])
    changed, changed_report = invoke(hostile, tmp_path / "with_query", strategy, 10.0)
    assert changed == selected
    assert changed_report["selected_ids"] == report["selected_ids"]
    assert changed_report["coverage"] == report["coverage"]
    assert changed_report["candidate_count"] == report["candidate_count"]


def test_insufficient_reading_budget_is_not_successful_calibration(tmp_path):
    manifest = write_rows(tmp_path / "candidates.jsonl", candidates())
    invoke(manifest, tmp_path / "empty", "coverage", 2.9, success=False)
