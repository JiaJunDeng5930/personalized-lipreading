"""Acceptance of expanding a real corpus without changing existing splits."""
import json
import os
from pathlib import Path

import pytest

from test_public_cli import run_command, write_jsonl


@pytest.fixture(scope="module")
def grid_data():
    value = os.environ.get("LIP3D_TEST_DATA")
    if not value:
        pytest.skip("Data preparation acceptance needs LIP3D_TEST_DATA with real GRID files")
    path = Path(value).resolve()
    assert path.is_dir(), path
    return path


def prepare(data, output, *extra, check=True):
    result = run_command(
        "scripts/prepare_grid.py", "--data", data,
        "--features", output.parent / "motion", "--output", output,
        "--seed", "6143", *extra, check=check,
    )
    rows = [json.loads(line) for line in output.read_text().splitlines() if line] if output.exists() else []
    return result, rows


def test_corpus_expansion_preserves_every_existing_split(tmp_path, grid_data):
    _, initial = prepare(
        grid_data, tmp_path / "initial.jsonl", "--limit", "12",
        "--test-count", "2", "--validation-count", "2", "--calibration-count", "1",
    )
    preserved = tmp_path / "preserved.jsonl"
    write_jsonl(preserved, [{"id": row["id"], "split": row["split"]} for row in initial])
    _, expanded = prepare(
        grid_data, tmp_path / "expanded.jsonl", "--limit", "20",
        "--preserve-splits", preserved,
        "--test-count", "4", "--validation-count", "4", "--calibration-count", "2",
    )
    old_assignments = {row["id"]: row["split"] for row in initial}
    new_assignments = {row["id"]: row["split"] for row in expanded}
    assert len(initial) == len(old_assignments) == 12
    assert len(expanded) == len(new_assignments) == 20
    assert old_assignments.items() <= new_assignments.items()
    assert {split: list(new_assignments.values()).count(split) for split in ["train", "validation", "calibration", "test"]} == {
        "train": 10, "validation": 4, "calibration": 2, "test": 4,
    }
    for row in expanded:
        assert Path(row["video"]).is_file()
        assert row["text"].strip()

    result, _ = prepare(
        grid_data, tmp_path / "conflicting.jsonl", "--limit", "20",
        "--preserve-splits", preserved,
        "--test-count", "1", "--validation-count", "4", "--calibration-count", "2",
        check=False,
    )
    assert result.returncode != 0
