"""Real-video acceptance through public CLIs; model assets are opt-in environment inputs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


def _run(project, work, label, arguments, *, success=True):
    env = {
        **os.environ,
        "PYTHONPATH": str(project / "src"),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    command = [str(value) for value in arguments]
    result = subprocess.run(
        command, cwd=project, env=env, capture_output=True, text=True, timeout=600
    )
    (work / f"{label}.log").write_text(
        json.dumps(command) + "\n" + result.stdout + result.stderr
    )
    if success:
        assert result.returncode == 0, (label, result.stdout, result.stderr)
    return result


def _write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _video_identity(path):
    import cv2

    capture = cv2.VideoCapture(str(path))
    assert capture.isOpened(), path
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = 0
    digest = hashlib.sha256()
    while True:
        read, pixels = capture.read()
        if not read:
            break
        digest.update(pixels.tobytes())
        frames += 1
    capture.release()
    assert frames > 0 and fps > 0
    return frames, fps, digest.hexdigest()


@pytest.fixture(scope="module")
def workflow(tmp_path_factory):
    names = {
        "original": "LIP3D_PERCEPTUAL_CHECKPOINT",
        "source": "LIP3D_PERCEPTUAL_SOURCE",
        "geometry": "LIP3D_FLAME_GEOMETRY",
        "spectre": "LIP3D_SPECTRE_CHECKPOINT",
        "landmarks": "LIP3D_LANDMARKS",
        "manifest": "LIP3D_PERCEPTUAL_MANIFEST",
        "thunder_source": "LIP3D_THUNDER_SOURCE",
        "thunder_backbone": "LIP3D_THUNDER_BACKBONE",
    }
    missing = [name for name in names.values() if name not in os.environ]
    # DEFENSE: Licensed weights and real videos are intentionally absent from source releases.
    if missing:
        pytest.skip("Real-video assets require " + ", ".join(missing))
    assets = {key: Path(os.environ[name]).resolve() for key, name in names.items()}
    for path in assets.values():
        assert path.exists(), path
    project = Path(__file__).resolve().parents[1]
    work = tmp_path_factory.mktemp("perceptual_mesh")
    rows = [json.loads(line) for line in assets["manifest"].read_text().splitlines()]
    calibration = [row for row in rows if row["split"] == "calibration"][:2]
    queries = [row for row in rows if row["split"] == "validation"][:1]
    assert len(calibration) == 2 and len(queries) == 1
    query = {key: queries[0][key] for key in ("id", "video", "split")}
    rows = [dict(row) for row in calibration] + [query]
    for index, row in enumerate(rows):
        row["features"] = str(work / f"motion_{index}.npz")
        row.pop("mesh_features", None)
    motion_manifest = _write_rows(work / "motion_input.jsonl", rows)
    identities = {row["id"]: _video_identity(row["video"]) for row in rows}
    prepared = work / "prepared"
    _run(project, work, "prepare", [
        sys.executable, "scripts/perceptual_mesh_prepare.py", "--checkpoint",
        assets["original"], "--output", prepared,
    ])
    backbone = prepared / "mesh_encoder.pt"
    _run(project, work, "safe_load", [
        sys.executable, "-c",
        "import sys, torch; torch.load(sys.argv[1], map_location='cpu', weights_only=True)",
        backbone,
    ])
    _run(project, work, "motion", [
        sys.executable, "scripts/extract_motion.py", "--manifest", motion_manifest,
        "--checkpoint", assets["spectre"], "--landmarks", assets["landmarks"],
        "--status", work / "motion_status.jsonl", "--device", "cpu", "--threads", 1,
        "--batch-size", 16, "--precision", "float32",
    ])
    feature_dir = work / "features"
    _run(project, work, "features", [
        sys.executable, "scripts/mesh_speech.py", "extract", "--manifest", motion_manifest,
        "--perceptual-source", assets["source"], "--backbone", backbone,
        "--geometry", assets["geometry"], "--output", feature_dir,
    ])
    manifest = feature_dir / "manifest.jsonl"
    feature_rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    recorded_seconds = sum(identities[row["id"]][0] / identities[row["id"]][1]
                           for row in rows[:2])
    adaptation = work / "adaptation"
    _run(project, work, "adapt", [
        sys.executable, "scripts/mesh_speech.py", "adapt", "--manifest", manifest,
        "--output", adaptation, "--kind", "temporal", "--steps", 2, "--batch-size", 2,
        "--budget-seconds", recorded_seconds + 2, "--prompt-seconds", 1,
        "--initialize-motion", project / "checkpoints/phoneme_adaptable_base.pt",
    ])
    checkpoint = adaptation / "checkpoint.pt"
    cached = work / "cached_prediction"
    _run(project, work, "cached_predict", [
        sys.executable, "scripts/mesh_speech.py", "predict", "--manifest", manifest,
        "--checkpoint", checkpoint, "--split", "validation", "--output", cached,
    ])
    silent = work / "query_silent.mkv"
    _run(project, work, "remove_audio", [
        "ffmpeg", "-v", "error", "-y", "-fflags", "+genpts", "-i", query["video"],
        "-map", "0:v:0", "-c:v", "copy", "-an", silent,
    ])
    assert _video_identity(silent) == identities[query["id"]]
    for name, video in (("raw", query["video"]), ("silent", silent)):
        _run(project, work, f"{name}_predict", [
            sys.executable, "scripts/mesh_speech_video.py", "--video", video,
            "--spectre-checkpoint", assets["spectre"], "--landmarks", assets["landmarks"],
            "--perceptual-source", assets["source"], "--backbone", backbone,
            "--geometry", assets["geometry"], "--checkpoint", checkpoint,
            "--output", work / name, "--precision", "float32", "--threads", 1,
        ])
    return {
        "project": project, "work": work, "assets": assets, "rows": rows,
        "feature_rows": feature_rows, "identities": identities, "checkpoint": checkpoint,
        "recorded_seconds": recorded_seconds, "query": query, "cached": cached,
    }


def test_real_video_preserves_clock_and_audio_independence(workflow):
    run = workflow
    for row in run["feature_rows"]:
        frame_count, fps, _ = run["identities"][row["id"]]
        assert fps == 25.0, "This acceptance input must exercise the 25 Hz source clock."
        with np.load(row["mesh_features"], allow_pickle=False) as features:
            timestamps = features["timestamps"]
            assert features["features"].shape == (2 * frame_count, 512)
            assert np.isfinite(features["features"]).all()
            np.testing.assert_allclose(np.diff(timestamps), 1 / 50, rtol=0, atol=1e-12)
            assert timestamps[-1] - timestamps[0] + 1 / 50 == pytest.approx(frame_count / fps)
    training = json.loads((run["work"] / "adaptation/training.json").read_text())
    assert training["recorded_seconds"] == pytest.approx(run["recorded_seconds"])
    assert training["prompt_seconds"] == 2
    assert training["total_calibration_seconds"] == pytest.approx(run["recorded_seconds"] + 2)
    private_ids = json.loads((run["cached"] / "private_id_map.json").read_text())
    opaque_id, = [key for key, value in private_ids.items() if value == run["query"]["id"]]
    with (
        np.load(run["cached"] / f"{opaque_id}.npz", allow_pickle=False) as cached,
        np.load(run["work"] / "raw/posterior.npz", allow_pickle=False) as raw,
        np.load(run["work"] / "silent/posterior.npz", allow_pickle=False) as silent,
    ):
        assert raw["log_probs"].shape == (2 * run["identities"][run["query"]["id"]][0],
                                          len(raw["symbols"]))
        assert np.isfinite(raw["log_probs"]).all()
        np.testing.assert_allclose(np.exp(raw["log_probs"]).sum(axis=1), 1, atol=1e-6)
        np.testing.assert_array_equal(cached["symbols"], raw["symbols"])
        np.testing.assert_array_equal(raw["symbols"], silent["symbols"])
        for field in ("logits", "log_probs"):
            np.testing.assert_allclose(cached[field], raw[field], rtol=2e-5, atol=2e-5)
            np.testing.assert_array_equal(raw[field], silent[field])


def test_real_other_mesh_prior_cannot_use_personal_head(workflow):
    run = workflow
    manifest = _write_rows(run["work"] / "other_prior_input.jsonl", [run["query"]])
    output = run["work"] / "other_prior_features"
    _run(run["project"], run["work"], "other_prior_features", [
        sys.executable, "scripts/mesh_speech.py", "extract", "--manifest", manifest,
        "--thunder-source", run["assets"]["thunder_source"], "--backbone",
        run["assets"]["thunder_backbone"], "--geometry", run["assets"]["geometry"],
        "--output", output,
    ])
    prediction = run["work"] / "incompatible_prediction"
    result = _run(run["project"], run["work"], "incompatible_predict", [
        sys.executable, "scripts/mesh_speech.py", "predict", "--manifest",
        output / "manifest.jsonl", "--checkpoint", run["checkpoint"], "--split",
        "validation", "--output", prediction,
    ], success=False)
    assert result.returncode != 0
    assert "incompatible" in (result.stdout + result.stderr).lower()
    assert not list(prediction.glob("*.npz"))
