"""Optional acceptance of training through its documented command line."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from test_public_cli import ROOT, RECOGNIZER, run_command, write_jsonl


@pytest.fixture(scope="module")
def training_rows():
    manifest = os.environ.get("LIP3D_TEST_MANIFEST")
    if not manifest:
        pytest.skip("Training acceptance needs LIP3D_TEST_MANIFEST with extracted real motion")
    path = Path(manifest).resolve()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    selected = []
    for split, count in [("train", 2), ("validation", 1), ("test", 1)]:
        candidates = [row for row in rows if row["split"] == split]
        if split != "test":
            candidates = [row for row in candidates if (path.parent / row["features"]).is_file()]
        assert len(candidates) >= count, f"Need {count} real {split} examples"
        for row in candidates[:count]:
            item = dict(row)
            features = Path(item["features"])
            if not features.is_absolute():
                features = path.parent / features
            if split != "test":
                assert features.is_file(), features
            item["features"] = str(features.resolve())
            selected.append(item)
    return selected


def train(manifest, output, *extra):
    run_command(
        "scripts/train_ctc.py", "--manifest", manifest, "--output", output,
        "--target", "phoneme", "--profile", "grid", "--epochs", "1",
        "--min-epochs", "1", "--patience", "1", "--batch-size", "2",
        "--threads", "1", "--device", "cpu", "--seed", "6143", "--no-augment",
        *extra,
    )
    checkpoint = output / "best.pt"
    assert checkpoint.is_file()
    return checkpoint


def infer(motion, checkpoint, output):
    run_command(
        "-m", "lip3d.cli", "--motion", motion, "--recognizer", checkpoint,
        "--output", output, "--device", "cpu", "--threads", "1",
    )
    with np.load(output / "posterior.npz") as result:
        return result["log_probs"].copy()


def test_training_is_independent_of_held_out_answers(tmp_path, training_rows):
    original = tmp_path / "original.jsonl"
    changed = tmp_path / "changed.jsonl"
    write_jsonl(original, training_rows)
    changed_rows = []
    for row in training_rows:
        item = dict(row)
        if item["split"] == "test":
            item["text"] = "PRIVATE_REFERENCE_orange_submarine_684923"
            item["word_spans"] = [{"start": 0, "end": 0.1, "text": item["text"]}]
        changed_rows.append(item)
    write_jsonl(changed, changed_rows)
    checkpoints = [
        train(original, tmp_path / "first_training"),
        train(changed, tmp_path / "second_training"),
    ]
    validation_motion = next(row["features"] for row in training_rows if row["split"] == "validation")
    first = infer(validation_motion, checkpoints[0], tmp_path / "first_inference")
    second = infer(validation_motion, checkpoints[1], tmp_path / "second_inference")
    np.testing.assert_array_equal(first, second)


def test_initialization_preserves_predictions_and_sampling_time(tmp_path, training_rows):
    manifest = tmp_path / "training.jsonl"
    write_jsonl(manifest, training_rows)
    checkpoint = train(manifest, tmp_path / "continued", "--initialize", RECOGNIZER, "--lr", "0")
    original_motion = ROOT / "examples/selected_motion.npz"
    before = infer(original_motion, RECOGNIZER, tmp_path / "before")
    after = infer(original_motion, checkpoint, tmp_path / "after")
    np.testing.assert_allclose(after, before, atol=2e-4, rtol=2e-4)

    with np.load(original_motion, allow_pickle=False) as source:
        values = {key: source[key] for key in source.files}
    times = values["timestamps"]
    # Add midpoint samples on the same piecewise-linear physical trajectory.
    # Original samples and the clip's duration are retained exactly.
    dense_times = np.empty(2 * len(times) - 1, dtype=times.dtype)
    dense_times[::2] = times
    dense_times[1::2] = (times[:-1] + times[1:]) / 2
    for name, value in list(values.items()):
        if name == "timestamps" or value.ndim == 0 or len(value) != len(times):
            continue
        dense = np.empty((len(dense_times), *value.shape[1:]), dtype=value.dtype)
        dense[::2] = value
        dense[1::2] = (value[:-1] + value[1:]) / 2
        values[name] = dense
    values["timestamps"] = dense_times
    dense_motion = tmp_path / "same_motion_at_twice_the_rate.npz"
    np.savez_compressed(dense_motion, **values)
    dense_result = infer(dense_motion, checkpoint, tmp_path / "dense_inference")
    np.testing.assert_allclose(dense_result, after, atol=2e-4, rtol=2e-4)
