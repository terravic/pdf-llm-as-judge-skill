"""Data models and schemas for Multi-Agent PDF Extraction and Consensus Evaluator."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
import json
import math
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_THINKING_BUDGET = 2048
SEGMENTED_COMB_BOX_TYPE = "segmented_comb_box"

_T = TypeVar("_T")


def _expect_optional(
    data: Dict[str, Any],
    key: str,
    expected_type: Type[_T],
    default: Optional[_T] = None,
) -> Optional[_T]:
    val = data.get(key)
    if val is None:
        return default
    if not isinstance(val, expected_type):
        raise ValueError(
            f"Expected {expected_type.__name__} or null for '{key}', got {type(val).__name__}"
        )
    return val


class CheckResult(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"


class FailureMode(str, Enum):
    NONE = "NONE"
    FORMAT_MISMATCH = "FORMAT_MISMATCH"
    MISSING_VALUE = "MISSING_VALUE"
    HALLUCINATION = "HALLUCINATION"
    WRONG_ENTITY = "WRONG_ENTITY"
    UNREADABLE_SOURCE = "UNREADABLE_SOURCE"
    TEMPLATE_INK_CONFLATION = "TEMPLATE_INK_CONFLATION"
    ILLEGIBLE_HANDWRITING = "ILLEGIBLE_HANDWRITING"
    CHECKBOX_MISINTERPRETED = "CHECKBOX_MISINTERPRETED"
    HANDWRITTEN_CORRECTION_IGNORED = "HANDWRITTEN_CORRECTION_IGNORED"
    PREFERRED_NAME_CONFUSED_WITH_LEGAL = "PREFERRED_NAME_CONFUSED_WITH_LEGAL"
    NAME_TRUNCATED = "NAME_TRUNCATED"
    CONFUSED_WITH_ENCOUNTER_DATE = "CONFUSED_WITH_ENCOUNTER_DATE"
    DIGIT_TRANSPOSITION = "DIGIT_TRANSPOSITION"
    FACILITY_ADDRESS_CONFUSED_AS_PATIENT = "FACILITY_ADDRESS_CONFUSED_AS_PATIENT"
    MISSING_SUITE_OR_APT = "MISSING_SUITE_OR_APT"
    WRONG_ZIP = "WRONG_ZIP"
    CONFUSED_WITH_GROUP_NUMBER = "CONFUSED_WITH_GROUP_NUMBER"
    CONFUSED_WITH_PAYER_ID = "CONFUSED_WITH_PAYER_ID"
    CHARACTER_ERROR = "CHARACTER_ERROR"
    SECONDARY_CODE_EXTRACTED_AS_PRIMARY = "SECONDARY_CODE_EXTRACTED_AS_PRIMARY"
    INVALID_ICD_FORMAT = "INVALID_ICD_FORMAT"
    OTHER = "OTHER"


class StatusClassification(str, Enum):
    UNANIMOUS_PASS = "UNANIMOUS_PASS"
    MAJORITY_PASS = "MAJORITY_PASS"
    CONTESTED = "CONTESTED"
    REJECTED = "REJECTED"


class RoutingAction(str, Enum):
    AUTO_ACCEPT = "Auto-Accept"
    AUTO_ACCEPT_WITH_WARNING = "Auto-Accept with Warning"
    ROUTE_TO_HITL = "Route to Human-in-the-Loop (HITL)"
    FLAG_FOR_RESUBMISSION = "Flag for Extraction Failure / Resubmission"


@dataclass
class SyntacticRule:
    required: bool = True
    type: str = "string"
    min_tokens: Optional[int] = None
    format_regex: Optional[str] = None
    masking_allowed: Optional[bool] = None
    expected_subfields: Optional[List[str]] = None
    enum_values: Optional[List[Any]] = None
    value_range: Optional[Dict[str, Any]] = None
    field_type: Optional[str] = None
    bounding_box: Optional[Tuple[float, float, float, float]] = None

    def to_prompt_dict(self) -> Dict[str, Any]:
        return {
            "required": self.required,
            "type": self.type,
            "min_tokens": self.min_tokens,
            "format_regex": self.format_regex,
            "masking_allowed": self.masking_allowed,
            "expected_subfields": self.expected_subfields,
            "enum_values": self.enum_values,
            "value_range": self.value_range,
        }


def _parse_bounding_box(raw: Any) -> Optional[Tuple[float, float, float, float]]:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError(f"bounding_box must be a 4-element list/tuple, got {raw!r}")
    coords: List[float] = []
    for v in raw:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"bounding_box coordinates must be numeric, got {raw!r}")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"bounding_box coordinates must be finite, got {raw!r}")
        coords.append(fv)
    ymin, xmin, ymax, xmax = coords
    if ymin >= ymax or xmin >= xmax:
        raise ValueError(
            f"Invalid bounding_box (expected ymin < ymax and xmin < xmax): {raw!r}"
        )
    if ymax <= 0.0 or xmax <= 0.0 or ymin >= 1.0 or xmin >= 1.0:
        raise ValueError(
            f"Normalized bounding_box falls completely outside [0.0, 1.0]: {raw!r}"
        )
    return (ymin, xmin, ymax, xmax)


@dataclass
class SemanticGroundingRule:
    source_section: str = ""
    verification_criteria: str = ""
    failure_modes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_section": self.source_section,
            "verification_criteria": self.verification_criteria,
            "failure_modes": self.failure_modes,
        }


@dataclass
class FieldExtractionCriteria:
    field_name: str
    syntactic_rules: SyntacticRule
    semantic_grounding_rules: SemanticGroundingRule
    field_type: Optional[str] = None
    bounding_box: Optional[Tuple[float, float, float, float]] = None

    @property
    def resolved_field_type(self) -> Optional[str]:
        return self.field_type or self.syntactic_rules.field_type

    @property
    def resolved_bounding_box(self) -> Optional[Tuple[float, float, float, float]]:
        return self.bounding_box or self.syntactic_rules.bounding_box

    @property
    def is_comb_field(self) -> bool:
        return self.resolved_field_type == SEGMENTED_COMB_BOX_TYPE

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> FieldExtractionCriteria:
        if not isinstance(data, dict):
            raise ValueError(
                f"Expected dict for FieldExtractionCriteria, got {type(data).__name__}"
            )
        field_name = data.get("field_name")
        if not isinstance(field_name, str) or not field_name.strip():
            raise ValueError("FieldExtractionCriteria requires a non-empty string 'field_name'")

        syn_raw = _expect_optional(data, "syntactic_rules", dict, default={})
        sem_raw = _expect_optional(data, "semantic_grounding_rules", dict, default={})
        assert syn_raw is not None and sem_raw is not None

        field_type = (
            data.get("field_type")
            if data.get("field_type") is not None
            else syn_raw.get("field_type")
        )
        if field_type is not None and not isinstance(field_type, str):
            raise ValueError(
                f"Expected str or null for 'field_type', got {type(field_type).__name__}"
            )
        bbox_raw = (
            data.get("bounding_box")
            if data.get("bounding_box") is not None
            else syn_raw.get("bounding_box")
        )
        bbox = _parse_bounding_box(bbox_raw)

        required_raw = syn_raw.get("required")
        if required_raw is None:
            required_val = True
        elif isinstance(required_raw, bool):
            required_val = required_raw
        else:
            raise ValueError(
                f"Expected bool or null for 'required', got {type(required_raw).__name__}"
            )

        masking_raw = syn_raw.get("masking_allowed")
        if masking_raw is not None and not isinstance(masking_raw, bool):
            raise ValueError(
                f"Expected bool or null for 'masking_allowed', got {type(masking_raw).__name__}"
            )

        min_tokens_raw = syn_raw.get("min_tokens")
        if min_tokens_raw is not None and (
            isinstance(min_tokens_raw, bool) or not isinstance(min_tokens_raw, int)
        ):
            raise ValueError(
                f"Expected int or null for 'min_tokens', got {type(min_tokens_raw).__name__}"
            )

        expected_subfields = _expect_optional(syn_raw, "expected_subfields", list)
        enum_values = _expect_optional(syn_raw, "enum_values", list)
        value_range = _expect_optional(syn_raw, "value_range", dict)
        failure_modes = _expect_optional(sem_raw, "failure_modes", list, default=[])
        assert failure_modes is not None

        syn = SyntacticRule(
            required=required_val,
            type=str(syn_raw.get("type") or "string"),
            min_tokens=min_tokens_raw,
            format_regex=syn_raw.get("format_regex"),
            masking_allowed=masking_raw,
            expected_subfields=expected_subfields,
            enum_values=enum_values,
            value_range=value_range,
            field_type=field_type,
            bounding_box=bbox,
        )
        sem = SemanticGroundingRule(
            source_section=str(sem_raw.get("source_section") or ""),
            verification_criteria=str(sem_raw.get("verification_criteria") or ""),
            failure_modes=failure_modes,
        )
        return cls(
            field_name=field_name,
            syntactic_rules=syn,
            semantic_grounding_rules=sem,
            field_type=field_type,
            bounding_box=bbox,
        )


@dataclass
class RubricSpec:
    rubric_version: str
    document_type: str
    extraction_criteria: List[FieldExtractionCriteria]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RubricSpec:
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict for RubricSpec, got {type(data).__name__}")
        raw_criteria = _expect_optional(data, "extraction_criteria", list, default=[])
        assert raw_criteria is not None
        criteria = [FieldExtractionCriteria.from_dict(item) for item in raw_criteria]
        version_raw = data.get("rubric_version")
        doc_type_raw = data.get("document_type")
        return cls(
            rubric_version=str(version_raw) if version_raw is not None else "1.0",
            document_type=str(doc_type_raw) if doc_type_raw is not None else "Document",
            extraction_criteria=criteria,
        )

    @classmethod
    def from_json_file(cls, filepath: str) -> RubricSpec:
        with open(filepath, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def get_field_criteria(self, field_name: str) -> Optional[FieldExtractionCriteria]:
        for c in self.extraction_criteria:
            if c.field_name == field_name:
                return c
        return None


@dataclass
class JudgeEvaluation:
    field_name: str
    syntactic_check: CheckResult
    grounding_check: CheckResult
    verdict: CheckResult
    failure_mode: str
    justification: str
    proposed_correction: Optional[Any] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> JudgeEvaluation:
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict for JudgeEvaluation, got {type(data).__name__}")
        syntactic_str = str(data.get("syntactic_check") or CheckResult.FAIL.value).strip().upper()
        grounding_str = str(data.get("grounding_check") or CheckResult.FAIL.value).strip().upper()
        verdict_str = str(data.get("verdict") or CheckResult.FAIL.value).strip().upper()

        syn_res = CheckResult.PASS if syntactic_str == CheckResult.PASS.value else CheckResult.FAIL
        gnd_res = CheckResult.PASS if grounding_str == CheckResult.PASS.value else CheckResult.FAIL
        verdict_res = (
            CheckResult.PASS
            if (verdict_str == CheckResult.PASS.value and syn_res == CheckResult.PASS and gnd_res == CheckResult.PASS)
            else CheckResult.FAIL
        )

        return cls(
            field_name=str(data.get("field_name") or ""),
            syntactic_check=syn_res,
            grounding_check=gnd_res,
            verdict=verdict_res,
            failure_mode=str(data.get("failure_mode") or FailureMode.NONE.value).strip() or FailureMode.NONE.value,
            justification=str(data.get("justification") or ""),
            proposed_correction=data.get("proposed_correction"),
        )


@dataclass
class JudgeReport:
    judge_id: str
    model_name: str
    thinking_budget: int
    evaluations: List[JudgeEvaluation]
    raw_response: Optional[str] = None
    execution_time_seconds: float = 0.0
    error: Optional[str] = None


@dataclass
class FieldConsensus:
    field_name: str
    candidate_value: Any
    agreement_count: int
    total_judges: int
    agreement_ratio: float
    status: StatusClassification
    confidence_band: str
    routing_action: RoutingAction
    accepted_value: Optional[Any]
    dissent_reasons: List[str]
    failure_modes_detected: List[str]
    proposed_corrections: List[Any]


@dataclass
class ExceptionDetail:
    field_name: str
    status: str
    candidate_value: Any
    agreement_ratio: str
    failure_modes: List[str]
    dissent_reasons: List[str]
    proposed_corrections: List[Any]
    recommended_routing: str


@dataclass
class PipelineReport:
    document_type: str
    rubric_version: str
    timestamp: str
    total_fields: int
    accepted_field_count: int
    contested_field_count: int
    rejected_field_count: int
    quorum_metadata: Dict[str, Any]
    candidate_extraction: Dict[str, Any]
    accepted_payload: Dict[str, Any]
    exceptions: List[Dict[str, Any]]
    consensus_breakdown: Dict[str, Any]
    audit_trail: List[Dict[str, Any]]
    extractor_model: str = DEFAULT_MODEL
    judge_model: str = DEFAULT_MODEL
    thinking_budget: int = DEFAULT_THINKING_BUDGET
    judge_reports: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

