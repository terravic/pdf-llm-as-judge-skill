"""Tests for Stage 3 deterministic consensus engine."""

import pytest
from pdf_consensus_evaluator.models import (
    CheckResult,
    JudgeEvaluation,
    JudgeReport,
    RubricSpec,
    StatusClassification,
    RoutingAction,
)
from pdf_consensus_evaluator.stage3_consensus import ConsensusEngine


def create_mock_judge_reports(
    num_judges: int,
    field_verdicts: dict[str, list[CheckResult]],
    failure_modes: dict[str, list[str]] = None,
    justifications: dict[str, list[str]] = None,
) -> list[JudgeReport]:
    """Helper to generate mock JudgeReport lists for testing consensus logic."""
    failure_modes = failure_modes or {}
    justifications = justifications or {}
    reports = []

    for j_idx in range(num_judges):
        evals = []
        for field_name, verdicts in field_verdicts.items():
            verdict = verdicts[j_idx] if j_idx < len(verdicts) else CheckResult.PASS
            f_mode = (
                failure_modes.get(field_name, ["NONE"] * num_judges)[j_idx]
                if verdict == CheckResult.FAIL
                else "NONE"
            )
            if verdict == CheckResult.FAIL:
                default_just = f"Dissent reason from judge {j_idx + 1}"
                just = justifications.get(field_name, [default_just] * num_judges)[j_idx]
            else:
                just = "Verified on page 1"
            evals.append(
                JudgeEvaluation(
                    field_name=field_name,
                    syntactic_check=verdict,
                    grounding_check=verdict,
                    verdict=verdict,
                    failure_mode=f_mode,
                    justification=just,
                    proposed_correction="CorrectValue" if verdict == CheckResult.FAIL else None,
                )
            )

        reports.append(
            JudgeReport(
                judge_id=f"judge_{j_idx + 1}",
                model_name="gemini-3.6-flash",
                thinking_budget=2048,
                evaluations=evals,
            )
        )
    return reports


def test_unanimous_pass_5_of_5():
    engine = ConsensusEngine()
    reports = create_mock_judge_reports(
        num_judges=5,
        field_verdicts={"patient_name": [CheckResult.PASS] * 5},
    )
    fc = engine.evaluate_field("patient_name", "Jane Doe", reports)
    assert fc.agreement_count == 5
    assert fc.total_judges == 5
    assert fc.agreement_ratio == 1.0
    assert fc.status == StatusClassification.UNANIMOUS_PASS
    assert fc.routing_action == RoutingAction.AUTO_ACCEPT
    assert fc.accepted_value == "Jane Doe"
    assert len(fc.dissent_reasons) == 0


def test_majority_pass_4_of_5():
    engine = ConsensusEngine()
    reports = create_mock_judge_reports(
        num_judges=5,
        field_verdicts={
            "patient_name": [
                CheckResult.PASS,
                CheckResult.PASS,
                CheckResult.PASS,
                CheckResult.PASS,
                CheckResult.FAIL,
            ]
        },
        failure_modes={"patient_name": ["NONE", "NONE", "NONE", "NONE", "NAME_TRUNCATED"]},
        justifications={"patient_name": ["", "", "", "", "Middle name initial missing."]},
    )
    fc = engine.evaluate_field("patient_name", "Jane Doe", reports)
    assert fc.agreement_count == 4
    assert fc.total_judges == 5
    assert fc.agreement_ratio == 0.8
    assert fc.status == StatusClassification.MAJORITY_PASS
    assert fc.routing_action == RoutingAction.AUTO_ACCEPT_WITH_WARNING
    assert fc.accepted_value == "Jane Doe"
    assert len(fc.dissent_reasons) == 1
    assert "NAME_TRUNCATED" in fc.failure_modes_detected


def test_contested_split_verdict_3_of_5():
    engine = ConsensusEngine()
    reports = create_mock_judge_reports(
        num_judges=5,
        field_verdicts={
            "diagnosis_code": [
                CheckResult.PASS,
                CheckResult.PASS,
                CheckResult.PASS,
                CheckResult.FAIL,
                CheckResult.FAIL,
            ]
        },
        failure_modes={"diagnosis_code": ["NONE", "NONE", "NONE", "SECONDARY_CODE_EXTRACTED_AS_PRIMARY", "SECONDARY_CODE_EXTRACTED_AS_PRIMARY"]},
    )
    fc = engine.evaluate_field("diagnosis_code", "I10", reports)
    assert fc.agreement_count == 3
    assert fc.total_judges == 5
    assert fc.agreement_ratio == 0.6
    assert fc.status == StatusClassification.CONTESTED
    assert fc.routing_action == RoutingAction.ROUTE_TO_HITL
    assert fc.accepted_value is None
    assert len(fc.dissent_reasons) == 2


def test_rejected_verdict_2_of_5_and_lower():
    engine = ConsensusEngine()
    reports = create_mock_judge_reports(
        num_judges=5,
        field_verdicts={
            "ssn": [
                CheckResult.PASS,
                CheckResult.PASS,
                CheckResult.FAIL,
                CheckResult.FAIL,
                CheckResult.FAIL,
            ]
        },
        failure_modes={"ssn": ["NONE", "NONE", "DIGIT_TRANSPOSITION", "DIGIT_TRANSPOSITION", "DIGIT_TRANSPOSITION"]},
    )
    fc = engine.evaluate_field("ssn", "987-65-4321", reports)
    assert fc.agreement_count == 2
    assert fc.total_judges == 5
    assert fc.agreement_ratio == 0.4
    assert fc.status == StatusClassification.REJECTED
    assert fc.routing_action == RoutingAction.FLAG_FOR_RESUBMISSION
    assert fc.accepted_value is None
    assert "DIGIT_TRANSPOSITION" in fc.failure_modes_detected


def test_degraded_quorum_resilience():
    engine = ConsensusEngine()
    # 4 judges successful, 1 errored out
    reports = create_mock_judge_reports(
        num_judges=4,
        field_verdicts={"field_a": [CheckResult.PASS] * 4},
    )
    # Add an errored judge
    reports.append(
        JudgeReport(
            judge_id="judge_5",
            model_name="gemini-3.6-flash",
            thinking_budget=2048,
            evaluations=[],
            error="Rate limit exceeded",
        )
    )
    fc = engine.evaluate_field("field_a", "Val", reports)
    assert fc.agreement_count == 4
    assert fc.total_judges == 4
    assert fc.status == StatusClassification.UNANIMOUS_PASS
    assert fc.accepted_value == "Val"


def test_phantom_dissent_exact_match_reconciliation():
    """Test that when dissenting judges propose the exact candidate value, it reconciles to PASS."""
    engine = ConsensusEngine()
    reports = [
        JudgeReport(
            judge_id="judge_1",
            model_name="gemini-3.6-flash",
            thinking_budget=2048,
            evaluations=[
                JudgeEvaluation(
                    field_name="patient.dob",
                    syntactic_check=CheckResult.PASS,
                    grounding_check=CheckResult.PASS,
                    verdict=CheckResult.PASS,
                    failure_mode="NONE",
                    justification="Verified on page 1",
                    proposed_correction=None,
                )
            ],
        ),
        JudgeReport(
            judge_id="judge_2",
            model_name="gemini-3.6-flash",
            thinking_budget=2048,
            evaluations=[
                JudgeEvaluation(
                    field_name="patient.dob",
                    syntactic_check=CheckResult.PASS,
                    grounding_check=CheckResult.PASS,
                    verdict=CheckResult.PASS,
                    failure_mode="NONE",
                    justification="Verified on page 1",
                    proposed_correction=None,
                )
            ],
        ),
        JudgeReport(
            judge_id="judge_3",
            model_name="gemini-3.6-flash",
            thinking_budget=2048,
            evaluations=[
                JudgeEvaluation(
                    field_name="patient.dob",
                    syntactic_check=CheckResult.FAIL,
                    grounding_check=CheckResult.FAIL,
                    verdict=CheckResult.FAIL,
                    failure_mode="CHAR_RECOGNITION_ERROR",
                    justification="Raw document reads 2/3/1944 without leading zeros.",
                    proposed_correction="02/03/1944",  # Matches candidate!
                )
            ],
        ),
        JudgeReport(
            judge_id="judge_4",
            model_name="gemini-3.6-flash",
            thinking_budget=2048,
            evaluations=[
                JudgeEvaluation(
                    field_name="patient.dob",
                    syntactic_check=CheckResult.FAIL,
                    grounding_check=CheckResult.FAIL,
                    verdict=CheckResult.FAIL,
                    failure_mode="CONFUSED_WITH_OTHER_DATES",
                    justification="Handwritten 2 3 1944 should be 02/03/1944.",
                    proposed_correction="02/03/1944",  # Matches candidate!
                )
            ],
        ),
        JudgeReport(
            judge_id="judge_5",
            model_name="gemini-3.6-flash",
            thinking_budget=2048,
            evaluations=[
                JudgeEvaluation(
                    field_name="patient.dob",
                    syntactic_check=CheckResult.PASS,
                    grounding_check=CheckResult.PASS,
                    verdict=CheckResult.PASS,
                    failure_mode="NONE",
                    justification="Verified on page 1",
                    proposed_correction=None,
                )
            ],
        ),
    ]

    fc = engine.evaluate_field("patient.dob", "02/03/1944", reports)
    # The 2 phantom dissents should be reconciled so agreement count is 5/5
    assert fc.agreement_count == 5
    assert fc.total_judges == 5
    assert fc.agreement_ratio == 1.0
    assert fc.status == StatusClassification.UNANIMOUS_PASS
    assert fc.routing_action == RoutingAction.AUTO_ACCEPT
    assert fc.accepted_value == "02/03/1944"
    assert len(fc.dissent_reasons) == 0


def test_phantom_dissent_date_format_normalization_reconciliation():
    """Test that date formatting differences (e.g. 2/3/1944 vs 02/03/1944) reconcile to PASS."""
    engine = ConsensusEngine()
    reports = [
        JudgeReport(
            judge_id="judge_1",
            model_name="gemini-3.6-flash",
            thinking_budget=2048,
            evaluations=[
                JudgeEvaluation(
                    field_name="dob",
                    syntactic_check=CheckResult.PASS,
                    grounding_check=CheckResult.PASS,
                    verdict=CheckResult.PASS,
                    failure_mode="NONE",
                    justification="Verified",
                    proposed_correction=None,
                )
            ],
        ),
        JudgeReport(
            judge_id="judge_2",
            model_name="gemini-3.6-flash",
            thinking_budget=2048,
            evaluations=[
                JudgeEvaluation(
                    field_name="dob",
                    syntactic_check=CheckResult.FAIL,
                    grounding_check=CheckResult.FAIL,
                    verdict=CheckResult.FAIL,
                    failure_mode="FORMAT_MISMATCH",
                    justification="Raw text is 2/3/1944",
                    proposed_correction="2/3/1944",
                )
            ],
        ),
    ]

    fc = engine.evaluate_field("dob", "02/03/1944", reports)
    assert fc.agreement_count == 2
    assert fc.total_judges == 2
    assert fc.status == StatusClassification.UNANIMOUS_PASS
    assert fc.accepted_value == "02/03/1944"


def test_custom_min_pass_ratio_respected_for_5_judges():
    """With min_pass_ratio=1.0, 4/5 must NOT auto-accept as MAJORITY_PASS."""
    engine = ConsensusEngine(min_pass_ratio=1.0)
    reports = create_mock_judge_reports(
        num_judges=5,
        field_verdicts={
            "ssn": [
                CheckResult.PASS,
                CheckResult.PASS,
                CheckResult.PASS,
                CheckResult.PASS,
                CheckResult.FAIL,
            ]
        },
    )
    fc = engine.evaluate_field("ssn", "987-65-4320", reports)
    assert fc.agreement_count == 4
    assert fc.total_judges == 5
    assert fc.status == StatusClassification.CONTESTED
    assert fc.routing_action == RoutingAction.ROUTE_TO_HITL
    assert fc.accepted_value is None


def test_large_panels_honor_min_pass_ratio():
    """8/10 and 12/15 meet default min_pass_ratio=0.8 and must be MAJORITY_PASS."""
    engine = ConsensusEngine(min_pass_ratio=0.8)

    reports_10 = create_mock_judge_reports(
        num_judges=10,
        field_verdicts={"f": [CheckResult.PASS] * 8 + [CheckResult.FAIL] * 2},
    )
    fc_10 = engine.evaluate_field("f", "val", reports_10)
    assert fc_10.status == StatusClassification.MAJORITY_PASS
    assert fc_10.accepted_value == "val"

    reports_15 = create_mock_judge_reports(
        num_judges=15,
        field_verdicts={"f": [CheckResult.PASS] * 12 + [CheckResult.FAIL] * 3},
    )
    fc_15 = engine.evaluate_field("f", "val", reports_15)
    assert fc_15.status == StatusClassification.MAJORITY_PASS
    assert fc_15.accepted_value == "val"

    reports_10_split = create_mock_judge_reports(
        num_judges=10,
        field_verdicts={"f": [CheckResult.PASS] * 7 + [CheckResult.FAIL] * 3},
    )
    fc_10_split = engine.evaluate_field("f", "val", reports_10_split)
    assert fc_10_split.status == StatusClassification.CONTESTED
    assert fc_10_split.accepted_value is None


def test_consensus_engine_rejects_invalid_ratio_bounds():
    for bad in (float("nan"), float("inf"), -0.1, 1.1):
        with pytest.raises(ValueError):
            ConsensusEngine(min_pass_ratio=bad)


@pytest.mark.parametrize(
    "candidate,proposed",
    [
        ("987-65-20", "987-65-0020"),   # Truncated SSN leading zeros
        ("1984/11/23", "1984-11-23"),   # Wrong date delimiter
        ("c50.912", "C50.912"),         # Case mismatch in code
        ("2/3/1944", "02/03/1944"),     # Candidate lacks required leading zeros
        (True, 1),                      # Bool vs int
        (False, 0),                     # Bool vs int
        ("12.4", 12.4),                 # String vs float
    ],
)
def test_format_and_type_mismatches_not_overturned(candidate, proposed):
    from pdf_consensus_evaluator.stage3_consensus import is_value_equivalent

    assert is_value_equivalent(candidate, proposed) is False

    engine = ConsensusEngine()
    reports = [
        JudgeReport(
            judge_id=f"judge_{i + 1}",
            model_name="gemini-3.8-flash",
            thinking_budget=2048,
            evaluations=[
                JudgeEvaluation(
                    field_name="target",
                    syntactic_check=CheckResult.FAIL,
                    grounding_check=CheckResult.PASS,
                    verdict=CheckResult.FAIL,
                    failure_mode="FORMAT_MISMATCH",
                    justification="Candidate violates rubric format/type.",
                    proposed_correction=proposed,
                )
            ],
        )
        for i in range(5)
    ]
    fc = engine.evaluate_field("target", candidate, reports)
    assert fc.agreement_count == 0
    assert fc.status == StatusClassification.REJECTED
    assert fc.accepted_value is None


def test_duplicate_field_evaluations_fail_closed():
    """If a single judge emits both PASS and FAIL for the same field, fail closed."""
    engine = ConsensusEngine()
    reports = [
        JudgeReport(
            judge_id="judge_1",
            model_name="gemini-3.8-flash",
            thinking_budget=2048,
            evaluations=[
                JudgeEvaluation(
                    field_name="ssn",
                    syntactic_check=CheckResult.PASS,
                    grounding_check=CheckResult.PASS,
                    verdict=CheckResult.PASS,
                    failure_mode="NONE",
                    justification="Initial pass",
                ),
                JudgeEvaluation(
                    field_name="ssn",
                    syntactic_check=CheckResult.PASS,
                    grounding_check=CheckResult.FAIL,
                    verdict=CheckResult.FAIL,
                    failure_mode="DIGIT_TRANSPOSITION",
                    justification="Duplicate entry found error",
                    proposed_correction="987-65-4320",
                ),
            ],
        )
    ]
    fc = engine.evaluate_field("ssn", "987-65-4321", reports)
    assert fc.agreement_count == 0
    assert fc.status == StatusClassification.REJECTED
    assert fc.failure_modes_detected == ["DIGIT_TRANSPOSITION"]


def test_empty_evaluations_reflected_in_quorum_metadata_and_deterministic_modes():
    from pdf_consensus_evaluator.models import (
        FieldExtractionCriteria,
        SemanticGroundingRule,
        SyntacticRule,
    )

    engine = ConsensusEngine()
    rubric = RubricSpec(
        rubric_version="1.0",
        document_type="TestDoc",
        extraction_criteria=[
            FieldExtractionCriteria(
                field_name="f1",
                syntactic_rules=SyntacticRule(),
                semantic_grounding_rules=SemanticGroundingRule(),
            )
        ],
    )
    empty_reports = [
        JudgeReport(
            judge_id=f"judge_{i + 1}",
            model_name="gemini-3.8-flash",
            thinking_budget=2048,
            evaluations=[],
            error=None,
        )
        for i in range(5)
    ]
    report = engine.aggregate(rubric, {"f1": "val"}, empty_reports)
    assert report.quorum_metadata["requested_judges"] == 5
    assert report.quorum_metadata["successful_judges"] == 0
    assert report.quorum_metadata["quorum_degraded"] is True
    assert report.consensus_breakdown["f1"]["total_judges"] == 0

    # Deterministic order of failure_modes_detected
    ordered_reports = create_mock_judge_reports(
        num_judges=4,
        field_verdicts={"f1": [CheckResult.FAIL] * 4},
        failure_modes={"f1": ["WRONG_ENTITY", "HALLUCINATION", "WRONG_ENTITY", "FORMAT_MISMATCH"]},
    )
    fc = engine.evaluate_field("f1", "bad", ordered_reports)
    assert fc.failure_modes_detected == ["WRONG_ENTITY", "HALLUCINATION", "FORMAT_MISMATCH"]


def test_agreement_ratio_percentage_uses_rounding_not_float_truncation():
    from pdf_consensus_evaluator.models import (
        FieldExtractionCriteria,
        SemanticGroundingRule,
        SyntacticRule,
    )

    engine = ConsensusEngine()
    rubric = RubricSpec(
        rubric_version="1.0",
        document_type="RoundingDoc",
        extraction_criteria=[
            FieldExtractionCriteria(
                field_name="f1",
                syntactic_rules=SyntacticRule(),
                semantic_grounding_rules=SemanticGroundingRule(),
            )
        ],
    )
    # 2/3 -> 0.667 -> must round to 67%, not truncate to 66%
    reports = create_mock_judge_reports(
        num_judges=3,
        field_verdicts={"f1": [CheckResult.PASS, CheckResult.PASS, CheckResult.FAIL]},
    )
    report = engine.aggregate(rubric, {"f1": "val"}, reports)
    assert report.consensus_breakdown["f1"]["agreement_ratio"] == "2/3 (67%)"


