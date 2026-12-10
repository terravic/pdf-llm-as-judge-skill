"""Stage 3: Deterministic Consensus Engine and Routing Aggregator."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from pdf_consensus_evaluator.models import (
    CheckResult,
    ExceptionDetail,
    FieldConsensus,
    JudgeReport,
    PipelineReport,
    RoutingAction,
    RubricSpec,
    StatusClassification,
)

logger = logging.getLogger("pdf_consensus_evaluator.stage3")


_PADDED_SLASH_DATE_RE = re.compile(r"^(\d{2})/(\d{2})/(\d{4})$")
_UNPADDED_SLASH_DATE_RE = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")
_PADDED_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_UNPADDED_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")


def normalize_comparable_value(val: Any) -> str:
    """Normalizes candidate or proposed values for comparable string representation."""
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, (dict, list)):
        return json.dumps(val, sort_keys=True, default=str).strip()

    return re.sub(r"\s+", " ", str(val).strip())


def _strict_equal(a: Any, b: Any) -> bool:
    """Checks exact structural equality without conflating bool with int/float."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_strict_equal(a[k], b[k]) for k in a)
    return a == b


def _is_canonical_date_vs_unpadded(candidate: str, proposed: str) -> bool:
    """Checks if candidate is a zero-padded date and proposed is the exact same date
    with the same delimiter and omitted leading zeros (e.g. '02/03/1944' vs '2/3/1944')."""
    m_cand = _PADDED_SLASH_DATE_RE.fullmatch(candidate)
    m_prop = _UNPADDED_SLASH_DATE_RE.fullmatch(proposed)
    if m_cand and m_prop:
        c_p1, c_p2, c_year = (int(g) for g in m_cand.groups())
        p_p1, p_p2, p_year = (int(g) for g in m_prop.groups())
        if (c_p1, c_p2, c_year) != (p_p1, p_p2, p_year):
            return False
        return (
            1000 <= c_year <= 2999
            and 1 <= c_p1 <= 31
            and 1 <= c_p2 <= 31
            and (c_p1 <= 12 or c_p2 <= 12)
        )

    m_cand_iso = _PADDED_ISO_DATE_RE.fullmatch(candidate)
    m_prop_iso = _UNPADDED_ISO_DATE_RE.fullmatch(proposed)
    if m_cand_iso and m_prop_iso:
        c_year, c_month, c_day = (int(g) for g in m_cand_iso.groups())
        p_year, p_month, p_day = (int(g) for g in m_prop_iso.groups())
        if (c_year, c_month, c_day) != (p_year, p_month, p_day):
            return False
        return 1000 <= c_year <= 2999 and 1 <= c_month <= 12 and 1 <= c_day <= 31

    return False


def is_value_equivalent(candidate: Any, proposed: Any) -> bool:
    """Checks whether a proposed correction is strictly equivalent to the candidate value."""
    if candidate is None or proposed is None:
        return False
    if isinstance(candidate, bool) != isinstance(proposed, bool):
        return False
    if isinstance(candidate, (int, float)) and isinstance(proposed, (int, float)):
        return candidate == proposed
    if type(candidate) is not type(proposed):
        return False
    if isinstance(candidate, (dict, list)):
        return _strict_equal(candidate, proposed)
    if isinstance(candidate, str):
        cand_clean = re.sub(r"\s+", " ", candidate.strip())
        prop_clean = re.sub(r"\s+", " ", proposed.strip())
        if cand_clean == prop_clean and cand_clean != "":
            return True
        return _is_canonical_date_vs_unpadded(cand_clean, prop_clean)
    return candidate == proposed


class ConsensusEngine:
    """Deterministic consensus and routing aggregator."""

    def __init__(
        self,
        min_pass_ratio: float = 0.8,  # Default 4/5 (0.8) for auto-accept
        contested_min_ratio: float = 0.5,  # 3/5 (0.6) is contested HITL
    ):
        if isinstance(min_pass_ratio, bool) or not math.isfinite(min_pass_ratio) or not (0.0 <= min_pass_ratio <= 1.0):
            raise ValueError(f"min_pass_ratio must be a finite float in [0.0, 1.0], got {min_pass_ratio!r}")
        if (
            isinstance(contested_min_ratio, bool)
            or not math.isfinite(contested_min_ratio)
            or not (0.0 <= contested_min_ratio <= 1.0)
        ):
            raise ValueError(
                f"contested_min_ratio must be a finite float in [0.0, 1.0], got {contested_min_ratio!r}"
            )
        self.min_pass_ratio = float(min_pass_ratio)
        self.contested_min_ratio = float(contested_min_ratio)

    def evaluate_field(
        self,
        field_name: str,
        candidate_value: Any,
        judge_reports: List[JudgeReport],
    ) -> FieldConsensus:
        """Computes consensus metrics for a single field across all available judge reports."""
        valid_reports = [r for r in judge_reports if r.error is None and r.evaluations]
        total_judges = len(valid_reports)

        if total_judges == 0:
            return FieldConsensus(
                field_name=field_name,
                candidate_value=candidate_value,
                agreement_count=0,
                total_judges=0,
                agreement_ratio=0.0,
                status=StatusClassification.REJECTED,
                confidence_band="Quorum Failure (0 judges)",
                routing_action=RoutingAction.FLAG_FOR_RESUBMISSION,
                accepted_value=None,
                dissent_reasons=["All judge evaluations failed or timed out"],
                failure_modes_detected=["UNREADABLE_SOURCE"],
                proposed_corrections=[],
            )

        passes = 0
        dissent_reasons: List[str] = []
        failure_modes: List[str] = []
        proposed_corrections: List[Any] = []

        for report in valid_reports:
            # Fail closed across duplicate field evaluations in a single judge report
            matching_evals = [
                ev for ev in report.evaluations if ev.field_name == field_name
            ]

            if not matching_evals:
                dissent_reasons.append(
                    f"[{report.judge_id}] Field omitted from judge output"
                )
                failure_modes.append("MISSING_VALUE")
                continue

            failing_evals = []
            for field_eval in matching_evals:
                eval_pass = field_eval.verdict == CheckResult.PASS
                if not eval_pass and field_eval.proposed_correction is not None:
                    if is_value_equivalent(candidate_value, field_eval.proposed_correction):
                        logger.info(
                            "Stage 3 Consensus: Reconciled phantom dissent for field '%s' from %s (proposed '%s' == candidate '%s')",
                            field_name,
                            report.judge_id,
                            field_eval.proposed_correction,
                            candidate_value,
                        )
                        eval_pass = True
                if not eval_pass:
                    failing_evals.append(field_eval)

            if not failing_evals:
                passes += 1
            else:
                for field_eval in failing_evals:
                    if field_eval.failure_mode and field_eval.failure_mode != "NONE":
                        failure_modes.append(field_eval.failure_mode)
                    if field_eval.justification:
                        dissent_reasons.append(
                            f"[{report.judge_id}] {field_eval.justification}"
                        )
                    if field_eval.proposed_correction is not None:
                        proposed_corrections.append(field_eval.proposed_correction)

        ratio = passes / total_judges

        # Unified ratio-based classification honoring configured min_pass_ratio for all panel sizes
        if passes == total_judges:
            status = StatusClassification.UNANIMOUS_PASS
            confidence = (
                "Very High Confidence (>=98%)"
                if total_judges >= 5
                else f"Unanimous Pass ({passes}/{total_judges})"
            )
            routing = RoutingAction.AUTO_ACCEPT
            accepted_val = candidate_value
        elif ratio >= self.min_pass_ratio:
            status = StatusClassification.MAJORITY_PASS
            confidence = (
                "High Confidence (90-95%)"
                if total_judges >= 5
                else f"Majority Pass ({passes}/{total_judges})"
            )
            routing = RoutingAction.AUTO_ACCEPT_WITH_WARNING
            accepted_val = candidate_value
        elif ratio >= self.contested_min_ratio:
            status = StatusClassification.CONTESTED
            confidence = (
                "Split Verdict (approx 60%)"
                if total_judges == 5 and passes == 3
                else f"Split Verdict ({passes}/{total_judges})"
            )
            routing = RoutingAction.ROUTE_TO_HITL
            accepted_val = None
        else:
            status = StatusClassification.REJECTED
            confidence = f"Low Confidence / Failure ({passes}/{total_judges})"
            routing = RoutingAction.FLAG_FOR_RESUBMISSION
            accepted_val = None

        return FieldConsensus(
            field_name=field_name,
            candidate_value=candidate_value,
            agreement_count=passes,
            total_judges=total_judges,
            agreement_ratio=round(ratio, 3),
            status=status,
            confidence_band=confidence,
            routing_action=routing,
            accepted_value=accepted_val,
            dissent_reasons=dissent_reasons,
            failure_modes_detected=list(dict.fromkeys(failure_modes)),
            proposed_corrections=proposed_corrections,
        )

    def aggregate(
        self,
        rubric: RubricSpec,
        candidate_extraction: Dict[str, Any],
        judge_reports: List[JudgeReport],
        extractor_model: str = "gemini-3.8-flash",
        judge_model: Optional[str] = None,
        thinking_budget: Optional[int] = None,
    ) -> PipelineReport:
        """Aggregates all field evaluations into a consolidated PipelineReport."""
        if judge_model is None and judge_reports:
            judge_model = judge_reports[0].model_name
        if thinking_budget is None and judge_reports:
            thinking_budget = judge_reports[0].thinking_budget
        resolved_judge_model = judge_model or "gemini-3.8-flash"
        resolved_thinking_budget = thinking_budget if thinking_budget is not None else 2048
        target_fields = [c.field_name for c in rubric.extraction_criteria]
        # Include any extra keys present in candidate extraction
        all_field_names = list(
            dict.fromkeys(target_fields + list(candidate_extraction.keys()))
        )

        field_consensus_list: List[FieldConsensus] = []
        accepted_payload: Dict[str, Any] = {}
        exceptions: List[Dict[str, Any]] = []
        consensus_breakdown: Dict[str, Any] = {}
        audit_trail: List[Dict[str, Any]] = []

        for field_name in all_field_names:
            candidate_val = candidate_extraction.get(field_name)
            fc = self.evaluate_field(
                field_name=field_name,
                candidate_value=candidate_val,
                judge_reports=judge_reports,
            )
            field_consensus_list.append(fc)

            consensus_breakdown[field_name] = {
                "agreement_count": fc.agreement_count,
                "total_judges": fc.total_judges,
                "agreement_ratio": f"{fc.agreement_count}/{fc.total_judges} ({int(fc.agreement_ratio * 100)}%)",
                "status": fc.status.value,
                "confidence_band": fc.confidence_band,
                "routing_action": fc.routing_action.value,
            }

            if fc.status in (StatusClassification.UNANIMOUS_PASS, StatusClassification.MAJORITY_PASS):
                accepted_payload[field_name] = fc.accepted_value
            else:
                exceptions.append(
                    asdict(
                        ExceptionDetail(
                            field_name=field_name,
                            status=fc.status.value,
                            candidate_value=candidate_val,
                            agreement_ratio=f"{fc.agreement_count}/{fc.total_judges}",
                            failure_modes=fc.failure_modes_detected,
                            dissent_reasons=fc.dissent_reasons,
                            proposed_corrections=fc.proposed_corrections,
                            recommended_routing=fc.routing_action.value,
                        )
                    )
                )

            # Field audit log
            audit_trail.append({
                "field_name": field_name,
                "candidate_value": candidate_val,
                "status": fc.status.value,
                "agreement_count": fc.agreement_count,
                "total_judges": fc.total_judges,
                "dissent_reasons": fc.dissent_reasons,
                "failure_modes": fc.failure_modes_detected,
                "proposed_corrections": fc.proposed_corrections,
            })

        total_fields = len(field_consensus_list)
        accepted_count = len(accepted_payload)
        contested_count = sum(
            1 for fc in field_consensus_list if fc.status == StatusClassification.CONTESTED
        )
        rejected_count = sum(
            1 for fc in field_consensus_list if fc.status == StatusClassification.REJECTED
        )

        valid_judges_count = sum(
            1 for r in judge_reports if r.error is None and r.evaluations
        )

        judge_reports_data = [
            {
                "judge_id": r.judge_id,
                "model_name": r.model_name,
                "thinking_budget": r.thinking_budget,
                "execution_time_seconds": round(r.execution_time_seconds, 2),
                "error": r.error,
                "evaluations": [
                    {
                        "field_name": ev.field_name,
                        "syntactic_check": ev.syntactic_check.value if hasattr(ev.syntactic_check, "value") else str(ev.syntactic_check),
                        "grounding_check": ev.grounding_check.value if hasattr(ev.grounding_check, "value") else str(ev.grounding_check),
                        "verdict": ev.verdict.value if hasattr(ev.verdict, "value") else str(ev.verdict),
                        "failure_mode": ev.failure_mode,
                        "justification": ev.justification,
                        "proposed_correction": ev.proposed_correction,
                    }
                    for ev in r.evaluations
                ],
            }
            for r in judge_reports
        ]

        report = PipelineReport(
            document_type=rubric.document_type,
            rubric_version=rubric.rubric_version,
            timestamp=datetime.now(timezone.utc).isoformat(),
            total_fields=total_fields,
            accepted_field_count=accepted_count,
            contested_field_count=contested_count,
            rejected_field_count=rejected_count,
            quorum_metadata={
                "requested_judges": len(judge_reports),
                "successful_judges": valid_judges_count,
                "quorum_degraded": valid_judges_count < len(judge_reports),
                "judge_errors": [
                    {"judge_id": r.judge_id, "error": r.error}
                    for r in judge_reports
                    if r.error is not None
                ],
            },
            candidate_extraction=candidate_extraction,
            accepted_payload=accepted_payload,
            exceptions=exceptions,
            consensus_breakdown=consensus_breakdown,
            audit_trail=audit_trail,
            extractor_model=extractor_model,
            judge_model=resolved_judge_model,
            thinking_budget=resolved_thinking_budget,
            judge_reports=judge_reports_data,
        )

        return report

