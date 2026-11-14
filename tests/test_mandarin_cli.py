"""Black-box Mandarin contracts, fixed before reading any implementation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


PROJECT = Path(os.environ.get("LIP3D_MANDARIN_PROJECT", Path(__file__).resolve().parents[1]))


def run_script(script, *arguments, success=True):
    env = dict(os.environ, PYTHONPATH=str(PROJECT / "src"),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run([sys.executable, str(PROJECT / "scripts" / script),
                             *map(str, arguments)], env=env, cwd=PROJECT,
                            text=True, capture_output=True, timeout=120)
    if success:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode != 0, result.stdout + result.stderr
    return result


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return path


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_labels_preserve_mandarin_units_and_lexical_reading():
    values = json.loads(run_script("mandarin.py", "labels", "--text", "女，雨。乌！局",
                                  "--unit", "initial_final").stdout)
    assert values["tokens"] == ["I:n", "F:v", "F:v", "F:u", "I:j", "F:v"]
    assert values["pinyin"] == ["nv", "yu", "wu", "ju"]
    assert values["pinyin_tone3"] == ["nv3", "yu3", "wu1", "ju2"]
    assert values["normalized_text"] == "女雨乌局"
    assert values["tone_policy"]

    lexical = json.loads(run_script("mandarin.py", "labels", "--text", "重庆音乐",
                                   "--unit", "tonal_syllable").stdout)
    assert lexical["tokens"] == ["chong2", "qing4", "yin1", "yue4"]
    assert lexical["pinyin_tone3"] == lexical["tokens"]
    untoned = json.loads(run_script("mandarin.py", "labels", "--text", "重庆音乐",
                                   "--unit", "syllable").stdout)
    assert untoned["tokens"] == ["chong", "qing", "yin", "yue"]

    # Chinese-LiPS candidate annotations contain this invisible formatting mark.
    formatted = json.loads(run_script("mandarin.py", "labels", "--text", "中文\u200c学习",
                                      "--unit", "syllable").stdout)
    assert formatted["normalized_text"] == "中文学习"
    assert formatted["tokens"] == ["zhong", "wen", "xue", "xi"]

    # External numeric labels have no agreed reading (e.g. a date versus a count).
    run_script("mandarin.py", "labels", "--text", "明天3点", "--unit", "initial_final", success=False)


def test_character_scoring_counts_missing_answers_as_deletions(tmp_path):
    references = write_rows(tmp_path / "references.jsonl", [
        {"id": "a", "text": "今天\u200c去公园"}, {"id": "b", "text": "天气很好"},
    ])
    predictions = write_rows(tmp_path / "predictions.jsonl", [{"id": "a", "text": "今天去花园"}])
    output = tmp_path / "score.json"
    run_script("evaluate_mandarin.py", "--manifest", references,
               "--predictions", predictions, "--output", output)
    score = json.loads(output.read_text())
    assert score["queries"] == 2
    assert score["reference_characters"] == 9
    assert score["character_errors"] == 5
    assert score["substitutions"] == 1
    assert score["deletions"] == 4
    assert score["insertions"] == 0
    assert score["cer"] == pytest.approx(5 / 9)
    assert score["missing_predictions"] == 1
    assert score["target_passed"] is False
    assert "wer" in score and score["reference_words"] > 0


@pytest.mark.parametrize("length,passed", [(20, False), (21, True)])
def test_character_target_is_strictly_below_five_percent(tmp_path, length, passed):
    references = write_rows(tmp_path / "references.jsonl", [{"id": "threshold", "text": "中" * length}])
    predictions = write_rows(tmp_path / "predictions.jsonl", [
        {"id": "threshold", "text": "中" * (length - 1) + "国"},
    ])
    output = tmp_path / "score.json"
    run_script("evaluate_mandarin.py", "--manifest", references,
               "--predictions", predictions, "--output", output)
    score = json.loads(output.read_text())
    assert score["character_errors"] == 1
    assert score["reference_characters"] == length
    assert score["cer"] == pytest.approx(1 / length)
    assert score["target_passed"] is passed


@pytest.mark.parametrize('architecture,source_normalization', [('gru', 'pooled'), ('temporal', 'speaker')])
def test_real_motion_training_adaptation_and_label_free_prediction(tmp_path, architecture, source_normalization):
    fixture = os.environ.get("LIP3D_MANDARIN_REAL_MANIFEST")
    if fixture is None:
        pytest.skip("Set LIP3D_MANDARIN_REAL_MANIFEST to real source/calibration/query recordings")
    rows = read_rows(Path(fixture))
    source = [row for row in rows if row["split"] == "train"]
    calibration = [row for row in rows if row["split"] == "calibration"]
    query = [row for row in rows if row["split"] == "query"]
    assert source and calibration and query
    assert {row["speaker"] for row in source}.isdisjoint({row["speaker"] for row in calibration})
    source_path = write_rows(tmp_path / "source.jsonl", source)
    calibration_path = write_rows(tmp_path / "calibration.jsonl", calibration)
    query_path = write_rows(tmp_path / "query.jsonl", [
        {key: row[key] for key in ("id", "split", "features")} for row in query
    ])
    base = tmp_path / "base"
    run_script("mandarin.py", "--threads", "1", "train", "--manifest", source_path,
               "--output", base, "--unit", "initial_final", "--steps", "4", "--batch-size", "1", "--seed", "921",
               "--architecture", architecture, '--source-normalization', source_normalization)
    assert (base / "checkpoint.pt").is_file()

    budget = sum(float(row["duration_seconds"]) + 1 for row in calibration)
    personal = tmp_path / "personal"
    run_script("mandarin.py", "--threads", "1", "train", "--manifest", calibration_path,
               "--base", base / "checkpoint.pt", "--output", personal,
               "--unit", "initial_final", "--steps", "4", "--batch-size", "1",
               "--budget-seconds", budget + .05, "--seed", "922")
    assert (personal / "checkpoint.pt").is_file()
    run_script("mandarin.py", "--threads", "1", "train", "--manifest", calibration_path,
               "--base", base / "checkpoint.pt", "--output", tmp_path / "overbudget",
               "--unit", "initial_final", "--steps", "1", "--batch-size", "1",
               "--budget-seconds", "0.5", success=False)

    clean_output, hostile_output = tmp_path / "clean", tmp_path / "hostile"
    run_script("mandarin.py", "--threads", "1", "predict", "--manifest", query_path,
               "--checkpoint", personal / "checkpoint.pt", "--output", clean_output,
               "--split", "query", "--beam", "4", "--top-n", "2")
    hostile = write_rows(tmp_path / "hostile.jsonl", [
        dict(row, text="INVALID_QUERY_TEXT_123", audio="/nonexistent/query.wav",
             word_spans=[{"start": -123, "end": 999, "text": "REFERENCE_MUST_NOT_BE_READ"}])
        for row in read_rows(query_path)
    ])
    run_script("mandarin.py", "--threads", "1", "predict", "--manifest", hostile,
               "--checkpoint", personal / "checkpoint.pt", "--output", hostile_output,
               "--split", "query", "--beam", "4", "--top-n", "2")
    clean_predictions = read_rows(clean_output / "predictions.jsonl")
    hostile_predictions = read_rows(hostile_output / "predictions.jsonl")
    assert {row["id"] for row in clean_predictions} == {row["id"] for row in query}
    assert [(r["id"], r["tokens"]) for r in clean_predictions] == [
        (r["id"], r["tokens"]) for r in hostile_predictions
    ]
    clean_posteriors = sorted((clean_output / "posteriors").glob("*.npz"))
    hostile_posteriors = sorted((hostile_output / "posteriors").glob("*.npz"))
    assert len(clean_posteriors) == len(query) == len(hostile_posteriors)
    for clean_path, hostile_path in zip(clean_posteriors, hostile_posteriors):
        with np.load(clean_path, allow_pickle=False) as clean, np.load(hostile_path, allow_pickle=False) as changed:
            logp = clean["log_probs"]
            assert logp.ndim == 2 and len(logp) > 0
            assert np.isfinite(logp).all()
            np.testing.assert_allclose(np.exp(logp).sum(-1), 1, atol=1e-5)
            np.testing.assert_array_equal(logp, changed["log_probs"])
            np.testing.assert_array_equal(clean["symbols"], changed["symbols"])
