"""Tests for models and RubricSpec parsing."""

import json
import os
import pytest
from pdf_consensus_evaluator.models import (
    CheckResult,
    FieldExtractionCriteria,
    JudgeEvaluation,
    RubricSpec,
    StatusClassification,
    SyntacticRule,
    SemanticGroundingRule,
)

SAMPLE_RUBRIC_PATH = os.path.join(
    os.path.dirname(__file__),
    "../samples/rubric_spec_healthcare_patient_intake_form.json",
)


def test_rubric_spec_from_json():
    assert os.path.exists(SAMPLE_RUBRIC_PATH), f"Sample rubric missing at {SAMPLE_RUBRIC_PATH}"
    rubric = RubricSpec.from_json_file(SAMPLE_RUBRIC_PATH)

    assert rubric.document_type == "Healthcare_Patient_Intake_Form"
    assert rubric.rubric_version == "2.0"
    assert len(rubric.extraction_criteria) == 6

    # Test individual field criteria
    ssn_crit = rubric.get_field_criteria("social_security_number")
    assert ssn_crit is not None
    assert ssn_crit.syntactic_rules.required is True
    assert ssn_crit.syntactic_rules.format_regex == "^\\d{3}-\\d{2}-\\d{4}$"
    assert "DIGIT_TRANSPOSITION" in ssn_crit.semantic_grounding_rules.failure_modes

    addr_crit = rubric.get_field_criteria("residential_address")
    assert addr_crit is not None
    assert addr_crit.syntactic_rules.type == "object"
    assert "street" in addr_crit.syntactic_rules.expected_subfields


def test_judge_evaluation_deserialization():
    raw_eval = {
        "field_name": "patient_full_name",
        "syntactic_check": "PASS",
        "grounding_check": "PASS",
        "verdict": "PASS",
        "failure_mode": "NONE",
        "justification": "Verified on page 1.",
        "proposed_correction": None,
    }
    je = JudgeEvaluation.from_dict(raw_eval)
    assert je.field_name == "patient_full_name"
    assert je.syntactic_check == CheckResult.PASS
    assert je.verdict == CheckResult.PASS
    assert je.failure_mode == "NONE"


def test_judge_evaluation_failure_deserialization():
    raw_eval = {
        "field_name": "social_security_number",
        "syntactic_check": "FAIL",
        "grounding_check": "FAIL",
        "verdict": "FAIL",
        "failure_mode": "DIGIT_TRANSPOSITION",
        "justification": "Page 1 shows 987-65-4320 but candidate had 987-65-4321.",
        "proposed_correction": "987-65-4320",
    }
    je = JudgeEvaluation.from_dict(raw_eval)
    assert je.verdict == CheckResult.FAIL
    assert je.failure_mode == "DIGIT_TRANSPOSITION"
    assert je.proposed_correction == "987-65-4320"


def test_type_hints_resolve_without_name_error():
    from typing import get_type_hints

    syn_hints = get_type_hints(SyntacticRule)
    crit_hints = get_type_hints(FieldExtractionCriteria)
    assert "bounding_box" in syn_hints
    assert "bounding_box" in crit_hints


def test_models_handle_null_and_non_dict_inputs():
    with pytest.raises(ValueError):
        RubricSpec.from_dict([])  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        FieldExtractionCriteria.from_dict("bad")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        JudgeEvaluation.from_dict("bad")  # type: ignore[arg-type]

    rubric = RubricSpec.from_dict({
        "rubric_version": None,
        "document_type": None,
        "extraction_criteria": None,
    })
    assert rubric.rubric_version == "1.0"
    assert rubric.document_type == "Document"
    assert rubric.extraction_criteria == []

    crit = FieldExtractionCriteria.from_dict({
        "field_name": "notes",
        "syntactic_rules": None,
        "semantic_grounding_rules": None,
    })
    assert crit.field_name == "notes"
    assert crit.syntactic_rules.required is True
    assert crit.semantic_grounding_rules.failure_modes == []


def test_judge_evaluation_strips_whitespace_and_enforces_check_consistency():
    je_ws = JudgeEvaluation.from_dict({
        "field_name": "patient_name",
        "syntactic_check": " pass ",
        "grounding_check": " PASS\n",
        "verdict": "  PASS  ",
        "failure_mode": " NONE ",
        "justification": "Ok",
    })
    assert je_ws.syntactic_check == CheckResult.PASS
    assert je_ws.grounding_check == CheckResult.PASS
    assert je_ws.verdict == CheckResult.PASS
    assert je_ws.failure_mode == "NONE"

    # Fail closed if verdict claims PASS while syntactic or grounding check failed
    je_syn_fail = JudgeEvaluation.from_dict({
        "field_name": "dob",
        "syntactic_check": "FAIL",
        "grounding_check": "PASS",
        "verdict": "PASS",
    })
    assert je_syn_fail.verdict == CheckResult.FAIL

    je_gnd_fail = JudgeEvaluation.from_dict({
        "field_name": "dob",
        "syntactic_check": "PASS",
        "grounding_check": "FAIL",
        "verdict": "PASS",
    })
    assert je_gnd_fail.verdict == CheckResult.FAIL


def test_syntactic_rule_preserves_enum_values_and_value_range():
    cancer_rubric_path = os.path.join(
        os.path.dirname(__file__),
        "../samples/rubric_spec_cancer_screening_lab_report.json",
    )
    rubric = RubricSpec.from_json_file(cancer_rubric_path)

    status_crit = rubric.get_field_criteria("cancer_signal_status")
    assert status_crit is not None
    assert status_crit.syntactic_rules.enum_values == [
        "SIGNAL DETECTED",
        "NO SIGNAL DETECTED",
        "INDETERMINATE",
    ]

    prob_crit = rubric.get_field_criteria("primary_origin_probability")
    assert prob_crit is not None
    assert prob_crit.syntactic_rules.value_range == {"min": 0.0, "max": 1.0}


def test_rubric_spec_from_utf8_bom_file(tmp_path):
    bom_file = tmp_path / "rubric_bom.json"
    payload = {
        "rubric_version": "1.0",
        "document_type": "BOM_Form",
        "extraction_criteria": [
            {
                "field_name": "id",
                "syntactic_rules": {"required": True, "type": "string"},
                "semantic_grounding_rules": {"source_section": "HEADER"},
            }
        ],
    }
    bom_file.write_bytes(b"\xef\xbb\xbf" + json.dumps(payload).encode("utf-8"))

    rubric = RubricSpec.from_json_file(str(bom_file))
    assert rubric.document_type == "BOM_Form"
    assert len(rubric.extraction_criteria) == 1


def test_exception_detail_uses_dissent_reasons():
    from dataclasses import fields
    from pdf_consensus_evaluator.models import ExceptionDetail

    field_names = {f.name for f in fields(ExceptionDetail)}
    assert "dissent_reasons" in field_names
    assert "justifications" not in field_names


def test_rubric_rejects_out_of_range_bbox_and_string_booleans():
    with pytest.raises(ValueError, match="outside"):
        FieldExtractionCriteria.from_dict({
            "field_name": "comb_id",
            "bounding_box": [1.2, 0.1, 1.5, 0.5],
        })

    with pytest.raises(ValueError, match="required"):
        FieldExtractionCriteria.from_dict({
            "field_name": "notes",
            "syntactic_rules": {"required": "false"},
        })

    with pytest.raises(ValueError, match="masking_allowed"):
        FieldExtractionCriteria.from_dict({
            "field_name": "ssn",
            "syntactic_rules": {"masking_allowed": "false"},
        })

    with pytest.raises(ValueError, match="min_tokens"):
        FieldExtractionCriteria.from_dict({
            "field_name": "name",
            "syntactic_rules": {"min_tokens": True},
        })

