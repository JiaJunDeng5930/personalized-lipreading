"""Acceptance tests for the documented command-line workflow.

No project implementation is imported. The supplied trained model and real
motion sample exercise inference; optional source assets exercise video input.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch


ROOT = Path(os.environ.get("LIP3D_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
RECOGNIZER = Path(os.environ.get("LIP3D_RECOGNIZER", ROOT / "checkpoints/phoneme.pt"))


def run_command(*arguments, timeout=180, check=True):
    environment = dict(os.environ)
    environment.update(
        PYTHONPATH=str(ROOT / "src"),
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    result = subprocess.run(
        [sys.executable, *map(str, arguments)],
        cwd=ROOT,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )
    if check:
        assert result.returncode == 0, result.stdout + result.stderr
    return result


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def infer_motion(path, output):
    run_command(
        "-m", "lip3d.cli", "--motion", path,
        "--recognizer", RECOGNIZER, "--output", output,
        "--device", "cpu", "--threads", "1",
    )


@pytest.fixture(scope="module")
def motion_result(tmp_path_factory):
    output = tmp_path_factory.mktemp("motion_inference")
    infer_motion(ROOT / "examples/selected_motion.npz", output)
    return output


def test_real_motion_preserves_probability_evidence(motion_result):
    with np.load(motion_result / "posterior.npz", allow_pickle=False) as posterior:
        log_probabilities = posterior["log_probs"]
        symbols = posterior["symbols"].tolist()
        assert log_probabilities.ndim == 2
        assert log_probabilities.shape[1] == len(symbols) == 40
        assert np.isfinite(log_probabilities).all()
        probabilities = np.exp(log_probabilities)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=2e-6)
        assert (probabilities > 0).sum(axis=1).min() > 1

    payload = read_json(motion_result / "phonemes.json")
    assert payload["frames"] == len(log_probabilities)
    assert len(payload["candidates"]) > 1
    assert 0 < payload["retained_sequence_probability_mass"] <= 1
    assert sum(item["conditional_probability"] for item in payload["candidates"]) == pytest.approx(1)
    assert len(payload["frame_evidence"]) == len(log_probabilities)
    for frame in payload["frame_evidence"]:
        shown = sum(phone["probability"] for phone in frame["phones"])
        assert frame["blank"] + shown + frame["other_phone_mass"] == pytest.approx(1)
    symbol_indices = {symbol: index for index, symbol in enumerate(symbols)}
    for candidate in payload["candidates"][:3]:
        target = torch.tensor([symbol_indices[phone] for phone in candidate["phones"]])
        loss = torch.nn.functional.ctc_loss(
            torch.tensor(log_probabilities, dtype=torch.float64).unsqueeze(1),
            target, [len(log_probabilities)], [len(target)], blank=0, reduction="sum",
        )
        assert candidate["log_probability"] == pytest.approx(-float(loss), abs=2e-5)


def test_motion_metadata_and_filename_do_not_reach_llm(tmp_path, motion_result):
    canary = "PRIVATE_REFERENCE_orange_submarine_684923"
    motion = tmp_path / (canary + ".npz")
    with np.load(ROOT / "examples/selected_motion.npz", allow_pickle=False) as source:
        values = {key: source[key] for key in source.files}
    values["metadata"] = json.dumps({
        "reference": canary,
        "word_spans": [{"start": 0.0, "end": 2.0, "text": canary}],
        "source_path": str(motion),
    })
    np.savez_compressed(motion, **values)
    output = tmp_path / "result"
    infer_motion(motion, output)
    assert canary not in (output / "llm_request.json").read_text(encoding="utf-8")
    with np.load(output / "posterior.npz") as actual, np.load(motion_result / "posterior.npz") as original:
        np.testing.assert_array_equal(actual["log_probs"], original["log_probs"])
    request = read_json(output / "llm_request.json")
    assert request["messages"]
    assert not (output / "text.json").exists()


def test_batch_requests_do_not_expose_manifest_answers(tmp_path):
    canary = "PRIVATE_REFERENCE_orange_submarine_684923"
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, [{
        "id": canary, "split": "test", "text": canary,
        "features": str(ROOT / "examples/selected_motion.npz"),
        "video": str(tmp_path / (canary + ".mpg")),
        "word_spans": [{"start": 0.0, "end": 2.0, "text": canary}],
    }])
    posterior_directory = tmp_path / "posteriors"
    run_command(
        "scripts/predict.py", "--manifest", manifest, "--checkpoint", RECOGNIZER,
        "--split", "test", "--output", posterior_directory,
    )
    output = tmp_path / "requests"
    run_command("scripts/llm_decode.py", "--posterior-dir", posterior_directory, "--output", output)
    requests = (output / "requests.jsonl").read_text(encoding="utf-8")
    assert requests.strip()
    assert canary not in requests
    assert str(ROOT / "examples/selected_motion.npz") not in requests


def test_invalid_motion_does_not_create_a_successful_transcript(tmp_path):
    motion = tmp_path / "invalid.npz"
    np.savez_compressed(motion, expression=np.zeros((10, 4)), pose=np.zeros((10, 6)), timestamps=np.arange(10) / 25)
    output = tmp_path / "result"
    result = run_command(
        "-m", "lip3d.cli", "--motion", motion,
        "--recognizer", RECOGNIZER, "--output", output,
        "--device", "cpu", "--threads", "1", check=False,
    )
    assert result.returncode != 0
    assert not (output / "text.json").exists()


def test_request_only_run_cannot_leave_a_stale_transcript(tmp_path):
    output = tmp_path / "reused_output"
    output.mkdir()
    old_prediction = json.loads((ROOT / "reports/test/posterior_llm/predictions.jsonl").read_text().splitlines()[0])
    (output / "text.json").write_text(json.dumps(old_prediction))
    result = run_command(
        "-m", "lip3d.cli", "--motion", ROOT / "examples/selected_motion.npz",
        "--recognizer", RECOGNIZER, "--output", output,
        "--device", "cpu", "--threads", "1", check=False,
    )
    # An implementation may reject a reused directory or replace its outputs.
    # A successful request-only run must not expose an older transcript as new.
    assert result.returncode != 0 or not (output / "text.json").exists()


def test_frozen_full_chain_result_is_reproducible(tmp_path):
    output = tmp_path / "metrics.json"
    run_command(
        "scripts/evaluate.py",
        "--manifest", "reports/test/evaluation_manifest.jsonl",
        "--predictions", "reports/test/posterior_llm/predictions.jsonl",
        "--split", "test", "--output", output,
    )
    metrics = read_json(output)
    assert metrics["samples"] == 18
    assert metrics["WER"]["reference_units"] == 108
    assert metrics["WER"]["errors"] == 23
    assert metrics["WER"]["error_rate"] == pytest.approx(23 / 108)


def test_scoring_counts_missing_and_failed_outputs(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    output = tmp_path / "metrics.json"
    write_jsonl(manifest, [
        {"id": "a", "split": "test", "text": "red green blue"},
        {"id": "b", "split": "test", "text": "one two"},
        {"id": "c", "split": "test", "text": "turn left now"},
    ])
    write_jsonl(predictions, [
        {"id": "a", "status": "ok", "text": "red green blue"},
        {"id": "c", "status": "failed", "text": "turn left now", "error": "LLM connection failed"},
    ])
    run_command(
        "scripts/evaluate.py", "--manifest", manifest,
        "--predictions", predictions, "--split", "test", "--output", output,
    )
    metrics = read_json(output)
    assert metrics["samples"] == 3
    assert metrics["failed_or_missing"] == 2
    assert metrics["WER"]["reference_units"] == 8
    assert metrics["WER"]["errors"] == 5
    assert metrics["WER"]["deletions"] == 5
    assert metrics["WER"]["error_rate"] == pytest.approx(5 / 8)


def test_llm_import_rejects_a_response_for_the_wrong_sample(tmp_path):
    posterior_directory = tmp_path / "posteriors"
    posterior_directory.mkdir()
    # This is a stored real model output. Only the externally supplied reply ID
    # is changed; the test exercises the documented import boundary.
    source = ROOT / "reports/test/phone_test"
    payload = json.loads((source / "blind_payloads.jsonl").read_text().splitlines()[0])
    sample_id = payload["id"]
    for suffix in [".json", ".npz"]:
        shutil.copyfile(source / (sample_id + suffix), posterior_directory / (sample_id + suffix))
    write_jsonl(posterior_directory / "blind_payloads.jsonl", [payload])
    (posterior_directory / "private_id_map.json").write_text(json.dumps({sample_id: "sample"}))
    responses = tmp_path / "responses.jsonl"
    write_jsonl(responses, [{"id": "different-sample", "candidates": [{"text": "red green blue"}]}])
    output = tmp_path / "decoded"
    result = run_command(
        "scripts/llm_decode.py", "--posterior-dir", posterior_directory,
        "--output", output, "--responses", responses, check=False,
    )
    predictions = output / "predictions.jsonl"
    if predictions.exists():
        rows = [json.loads(line) for line in predictions.read_text().splitlines() if line]
        assert all(row.get("status") != "ok" for row in rows)
        assert all(not row.get("text") for row in rows)
    else:
        assert result.returncode != 0


@pytest.fixture(scope="module")
def video_assets():
    names = ["LIP3D_TEST_VIDEO", "LIP3D_SPECTRE_CHECKPOINT", "LIP3D_LANDMARKS"]
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        pytest.skip("Real video acceptance needs " + ", ".join(missing))
    paths = [Path(os.environ[name]).resolve() for name in names]
    for path in paths:
        assert path.is_file(), path
    return paths


def test_video_to_probabilities_preserves_visual_input(tmp_path, video_assets):
    video, spectre, landmarks = video_assets
    assert shutil.which("ffmpeg"), "ffmpeg is required for the video acceptance test"
    silent_copy = tmp_path / "PRIVATE_REFERENCE_orange_submarine_684923.mkv"
    # MPEG fixtures may omit presentation timestamps; remuxing needs generated
    # timestamps even though the coded video itself is copied without changes.
    conversion = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-fflags", "+genpts", "-i", str(video), "-map", "0:v:0", "-c:v", "copy", "-an", str(silent_copy)],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60,
    )
    assert conversion.returncode == 0, conversion.stderr
    repeated_frames = tmp_path / "same_visual_motion_at_50fps.mkv"
    conversion = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(video), "-map", "0:v:0",
         "-vf", "fps=50", "-c:v", "ffv1", "-an", str(repeated_frames)],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60,
    )
    assert conversion.returncode == 0, conversion.stderr
    outputs = [tmp_path / "original", tmp_path / "silent", tmp_path / "repeated"]
    for input_video, output, batch_size in zip([video, silent_copy, repeated_frames], outputs, [16, 7, 16]):
        run_command(
            "-m", "lip3d.cli", "--video", input_video,
            "--spectre-checkpoint", spectre, "--landmarks", landmarks,
            "--recognizer", RECOGNIZER, "--output", output,
            "--device", "cpu", "--threads", "1", "--batch-size", batch_size,
            timeout=300,
        )
        for name in ["motion.npz", "posterior.npz", "phonemes.json", "llm_request.json", "run.json"]:
            assert (output / name).is_file(), name
        request = (output / "llm_request.json").read_text(encoding="utf-8")
        assert "PRIVATE_REFERENCE_orange_submarine_684923" not in request
        assert str(input_video) not in request
    for output in outputs[1:]:
        for filename, fields in [("motion.npz", ["expression", "pose", "timestamps"]), ("posterior.npz", ["log_probs"])]:
            with np.load(outputs[0] / filename) as first, np.load(output / filename) as second:
                for field in fields:
                    np.testing.assert_allclose(first[field], second[field], atol=2e-4, rtol=2e-4)

