"""Black-box acceptance of complete-sequence probability mixing.

The probability oracle is PyTorch CTCLoss over exported arrays, independently
of the application's scorer and beam search. No project implementation is
imported, and every system operation uses a public command-line entry point.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from test_public_cli import ROOT, read_json, run_command, write_jsonl


RECOGNIZER = Path(os.environ.get(
    "LIP3D_RECOGNIZER", ROOT / "checkpoints/personal_s2_300.pt",
))
CANARY = "PRIVATE_REFERENCE_silver_canoe_381942"


def load_export(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def sequence_probability(export, phones):
    symbols = export["symbols"].tolist()
    target = torch.tensor([symbols.index(phone) for phone in phones], dtype=torch.long)
    components = []
    for index, weight in enumerate(export["mixture_weights"]):
        log_probs = torch.tensor(export[f"log_probs_{index}"], dtype=torch.float64)
        loss = torch.nn.functional.ctc_loss(
            log_probs.unsqueeze(1), target,
            [len(log_probs)], [len(target)], blank=symbols.index("<blank>"),
            reduction="sum", zero_infinity=False,
        )
        components.append(-float(loss) + math.log(float(weight)))
    return float(np.logaddexp.reduce(components))


@pytest.fixture(scope="module")
def speed_outputs(tmp_path_factory):
    directory = tmp_path_factory.mktemp("speed_mixture")
    motion = directory / f"{CANARY}.npz"
    values = load_export(ROOT / "examples/selected_motion.npz")
    values["metadata"] = json.dumps({"reference": CANARY, "source_path": str(motion)})
    np.savez_compressed(motion, **values)
    common = ["--recognizer", RECOGNIZER, "--temperature", "1.8", "--beam", "32",
              "--top-n", "8", "--threads", "1", "--device", "cpu"]
    for mode in ("single", "mixture"):
        run_command(
            "-m", "lip3d.cli", "--motion", motion, "--output", directory / mode,
            "--llm-mode", "posterior", *common,
            *(["--speed-ensemble"] if mode == "mixture" else []),
        )
    manifest = directory / "manifest.jsonl"
    write_jsonl(manifest, [{
        "id": CANARY, "split": "test", "text": CANARY, "features": str(motion),
        "video": str(directory / f"{CANARY}.mpg"),
        "word_spans": [{"start": 0.0, "end": 2.0, "text": CANARY}],
    }])
    run_command(
        "scripts/predict.py", "--manifest", manifest, "--checkpoint", RECOGNIZER,
        "--output", directory / "batch", "--split", "test", "--temperature", "1.8",
        "--beam", "32", "--top-n", "8", "--speed-ensemble",
    )
    return directory


def test_speed_mixture_is_an_arithmetic_mean_of_sequence_probabilities(speed_outputs):
    export = load_export(speed_outputs / "mixture/posterior.npz")
    single = load_export(speed_outputs / "single/posterior.npz")
    payload = read_json(speed_outputs / "mixture/phonemes.json")
    assert payload["schema"] == "lip3d.phoneme-mixture.v1"
    np.testing.assert_array_equal(export["speed_scales"], [1.0, 0.9, 1.1])
    np.testing.assert_allclose(export["mixture_weights"], [1 / 3] * 3, atol=1e-15)
    np.testing.assert_array_equal(export["logits_0"], single["logits"])
    np.testing.assert_array_equal(export["log_probs_0"], single["log_probs"])
    lengths = [len(export[f"log_probs_{index}"]) for index in range(3)]
    assert len(set(lengths)) == 3
    for index, speed in enumerate(export["speed_scales"]):
        assert abs(lengths[index] * speed - lengths[0]) <= speed

    candidates = payload["candidates"]
    assert len(candidates) > 1
    scores = np.asarray([sequence_probability(export, candidate["phones"])
                         for candidate in candidates])
    np.testing.assert_allclose([candidate["log_probability"] for candidate in candidates],
                               scores, atol=3e-5, rtol=0)
    retained_log_mass = float(np.logaddexp.reduce(scores))
    assert 0 < payload["retained_sequence_probability_mass"] <= 1
    assert payload["retained_sequence_probability_mass"] == pytest.approx(
        math.exp(retained_log_mass), rel=4e-5,
    )
    np.testing.assert_allclose([candidate["conditional_probability"] for candidate in candidates],
                               np.exp(scores - retained_log_mass), atol=3e-5, rtol=0)
    assert sum(candidate["conditional_probability"] for candidate in candidates) == pytest.approx(1)
    assert np.all(np.diff(scores) <= 3e-5)

    batch_files = list((speed_outputs / "batch").glob("*.npz"))
    assert len(batch_files) == 1
    batch = load_export(batch_files[0])
    assert set(batch) == set(export)
    for name in export:
        np.testing.assert_array_equal(batch[name], export[name])


def test_mixture_requests_keep_references_and_paths_private(speed_outputs):
    output = speed_outputs / "requests"
    run_command("scripts/llm_decode.py", "--posterior-dir", speed_outputs / "batch",
                "--output", output, "--mode", "posterior")
    texts = [(speed_outputs / "mixture/llm_request.json").read_text(),
             (output / "requests.jsonl").read_text()]
    for text in texts:
        assert text.strip()
        assert CANARY not in text
        assert str(speed_outputs) not in text
        request = json.loads(text)
        evidence = json.loads(next(message["content"] for message in request["messages"]
                                   if message["role"] == "user"))
        assert evidence["candidates"]
        assert evidence["speed_scales"] == [1.0, 0.9, 1.1]
        np.testing.assert_allclose(evidence["mixture_weights"], [1 / 3] * 3)
    run = read_json(speed_outputs / "mixture/run.json")
    assert run["status"] == "request_exported"
    assert not (speed_outputs / "mixture/text.json").exists()


def test_imported_replies_are_rescored_by_the_exported_mixture(speed_outputs):
    posterior_directory = speed_outputs / "batch"
    payload = json.loads((posterior_directory / "blind_payloads.jsonl").read_text())
    export = load_export(posterior_directory / f"{payload['id']}.npz")
    # These words each have one pronunciation; the oracle does not import the
    # application's dictionary or candidate-rescoring implementation.
    pronunciations = {"pin": ["P", "IH", "N"], "bin": ["B", "IH", "N"]}
    scores = {word: sequence_probability(export, phones) for word, phones in pronunciations.items()}
    ordered = sorted(scores, key=scores.get)
    assert scores[ordered[1]] - scores[ordered[0]] > 1e-3
    responses = speed_outputs / "responses.jsonl"
    write_jsonl(responses, [{"id": payload["id"],
                            "candidates": [{"text": word} for word in ordered]}])
    for policy, expected in [("llm", ordered[0]), ("phonetic", ordered[1])]:
        output = speed_outputs / f"imported_{policy}"
        run_command("scripts/llm_decode.py", "--posterior-dir", posterior_directory,
                    "--responses", responses, "--output", output, "--policy", policy)
        result = json.loads((output / "predictions.jsonl").read_text())
        assert result["status"] == "ok"
        assert result["text"] == expected
        assert result["llm_first"] == ordered[0]
        assert result["phonetic_reranked"] == ordered[1]
        for candidate in result["candidates"]:
            assert candidate["status"] == "ok"
            assert candidate["log_phonetic_probability"] == pytest.approx(
                scores[candidate["text"]], abs=4e-5,
            )
