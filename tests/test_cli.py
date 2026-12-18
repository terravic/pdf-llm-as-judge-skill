"""CLI validation, parity, and stdout JSON hygiene tests for cli.py and scripts/evaluate_candidate.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from pdf_consensus_evaluator import cli

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PDF = str(REPO_ROOT / "samples" / "healthcare_patient_intake_form.pdf")
SAMPLE_RUBRIC = str(REPO_ROOT / "samples" / "rubric_spec_healthcare_patient_intake_form.json")
SAMPLE_CANDIDATE = str(REPO_ROOT / "samples" / "expected_candidate_healthcare_patient_intake_form.json")


def _load_evaluate_candidate_module():
    script_path = REPO_ROOT / "scripts" / "evaluate_candidate.py"
    spec = importlib.util.spec_from_file_location("evaluate_candidate_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--num-judges", "0"],
        ["--num-judges", "-2"],
        ["--thinking-budget", "-1"],
        ["--min-pass-ratio", "nan"],
        ["--min-pass-ratio", "inf"],
        ["--min-pass-ratio", "1.5"],
        ["--min-pass-ratio", "-0.1"],
        ["--api-key", ""],
        ["--api-key", "   "],
        ["--judge-model", ""],
        ["--judge-model", "bad/model?x=1"],
        ["--extractor-model", "bad/model?x=1"],
        ["--candidate-json", ""],
        ["--output", ""],
        ["--dashboard", ""],
    ],
)
def test_cli_rejects_invalid_numeric_and_api_key_bounds(extra_args):
    argv = [
        "--document", SAMPLE_PDF,
        "--rubric", SAMPLE_RUBRIC,
        "--no-dashboard",
        *extra_args,
    ]
    assert cli.main(argv) == 1


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--num-judges", "0"],
        ["--thinking-budget", "-1"],
        ["--min-pass-ratio", "nan"],
        ["--min-pass-ratio", "1.5"],
        ["--api-key", ""],
    ],
)
def test_evaluate_candidate_rejects_invalid_bounds(extra_args):
    eval_mod = _load_evaluate_candidate_module()
    argv = [
        "--document", SAMPLE_PDF,
        "--rubric", SAMPLE_RUBRIC,
        "--candidate-json", SAMPLE_CANDIDATE,
        "--no-dashboard",
        *extra_args,
    ]
    assert eval_mod.main(argv) == 1


def test_both_clis_reject_directories_and_non_dict_or_malformed_candidate_json(tmp_path):
    eval_mod = _load_evaluate_candidate_module()

    # Directory passed as --document
    assert cli.main(["--document", str(tmp_path), "--rubric", SAMPLE_RUBRIC, "--no-dashboard"]) == 1
    assert eval_mod.main([
        "--document", str(tmp_path),
        "--rubric", SAMPLE_RUBRIC,
        "--candidate-json", SAMPLE_CANDIDATE,
        "--no-dashboard",
    ]) == 1

    # Array-shaped candidate JSON
    arr_json = tmp_path / "array_candidate.json"
    arr_json.write_text("[1, 2, 3]", encoding="utf-8")
    assert cli.main([
        "--document", SAMPLE_PDF,
        "--rubric", SAMPLE_RUBRIC,
        "--candidate-json", str(arr_json),
        "--no-dashboard",
    ]) == 1
    assert eval_mod.main([
        "--document", SAMPLE_PDF,
        "--rubric", SAMPLE_RUBRIC,
        "--candidate-json", str(arr_json),
        "--no-dashboard",
    ]) == 1

    # Malformed candidate JSON
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert cli.main([
        "--document", SAMPLE_PDF,
        "--rubric", SAMPLE_RUBRIC,
        "--candidate-json", str(bad_json),
        "--no-dashboard",
    ]) == 1
    assert eval_mod.main([
        "--document", SAMPLE_PDF,
        "--rubric", SAMPLE_RUBRIC,
        "--candidate-json", str(bad_json),
        "--no-dashboard",
    ]) == 1


def test_cli_omitting_output_emits_pure_json_on_stdout_and_summary_on_stderr(capsys):
    mock_eval = {
        "evaluations": [
            {
                "field_name": k,
                "syntactic_check": "PASS",
                "grounding_check": "PASS",
                "verdict": "PASS",
                "failure_mode": "NONE",
                "justification": "ok",
                "proposed_correction": None,
            }
            for k in json.loads(Path(SAMPLE_CANDIDATE).read_text(encoding="utf-8"))
        ]
    }

    with patch("pdf_consensus_evaluator.gemini_client.GeminiClient.generate_content", return_value=mock_eval):
        rc = cli.main([
            "--document", SAMPLE_PDF,
            "--rubric", SAMPLE_RUBRIC,
            "--candidate-json", SAMPLE_CANDIDATE,
            "--no-dashboard",
            "--api-key", "mock-key",
        ])

    assert rc == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["document_type"] == "Healthcare_Patient_Intake_Form"
    assert "--- Pipeline Summary ---" not in captured.out
    assert "--- Pipeline Summary ---" in captured.err


def test_evaluate_candidate_forwards_min_pass_ratio_and_reads_utf8_bom(tmp_path):
    eval_mod = _load_evaluate_candidate_module()
    bom_candidate = tmp_path / "candidate_bom.json"
    candidate_data = json.loads(Path(SAMPLE_CANDIDATE).read_text(encoding="utf-8"))
    bom_candidate.write_bytes(b"\xef\xbb\xbf" + json.dumps(candidate_data).encode("utf-8"))
    out_json = tmp_path / "eval_out.json"

    call_idx = {"n": 0}

    def mock_judge(model, prompt, **kwargs):
        call_idx["n"] += 1
        # 4 PASS, 1 FAIL on patient_full_name -> at --min-pass-ratio 1.0 must be CONTESTED
        verdict = "FAIL" if call_idx["n"] == 5 else "PASS"
        evals = []
        for k in candidate_data:
            if k == "patient_full_name" and verdict == "FAIL":
                evals.append({
                    "field_name": k,
                    "syntactic_check": "PASS",
                    "grounding_check": "FAIL",
                    "verdict": "FAIL",
                    "failure_mode": "NAME_TRUNCATED",
                    "justification": "Dissent",
                    "proposed_correction": "Different Name",
                })
            else:
                evals.append({
                    "field_name": k,
                    "syntactic_check": "PASS",
                    "grounding_check": "PASS",
                    "verdict": "PASS",
                    "failure_mode": "NONE",
                    "justification": "ok",
                    "proposed_correction": None,
                })
        return {"evaluations": evals}

    with patch("pdf_consensus_evaluator.gemini_client.GeminiClient.generate_content", side_effect=mock_judge):
        rc = eval_mod.main([
            "--document", SAMPLE_PDF,
            "--rubric", SAMPLE_RUBRIC,
            "--candidate-json", str(bom_candidate),
            "--output", str(out_json),
            "--no-dashboard",
            "--min-pass-ratio", "1.0",
            "--api-key", "mock-key",
        ])

    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["consensus_breakdown"]["patient_full_name"]["status"] == "CONTESTED"
    assert "patient_full_name" not in report["accepted_payload"]
