"""Stage 2: Parallel LLM-as-a-Judge Panel with thinking mode enabled."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import time
from typing import Any, Dict, List, Optional, Tuple

from pdf_consensus_evaluator.comb_filter import (
    auto_detect_comb_rois,
    is_image_file,
    load_image,
    prepare_crop_payload,
)
from pdf_consensus_evaluator.gemini_client import GeminiClient
from pdf_consensus_evaluator.models import (
    CheckResult,
    DEFAULT_MODEL,
    DEFAULT_THINKING_BUDGET,
    FailureMode,
    JudgeEvaluation,
    JudgeReport,
    RubricSpec,
)

logger = logging.getLogger("pdf_consensus_evaluator.stage2")


class Stage2JudgePanel:
    """Orchestrates parallel LLM judges with reasoning/thinking enabled."""

    DEFAULT_MODEL = DEFAULT_MODEL
    DEFAULT_THINKING_BUDGET = DEFAULT_THINKING_BUDGET
    DEFAULT_NUM_JUDGES = 5
    DEFAULT_JUDGE_TIMEOUT = 90.0

    def __init__(
        self,
        client: Optional[GeminiClient] = None,
        model: str = DEFAULT_MODEL,
        thinking_budget: int = DEFAULT_THINKING_BUDGET,
        num_judges: int = DEFAULT_NUM_JUDGES,
        judge_timeout: float = DEFAULT_JUDGE_TIMEOUT,
        base_temperature: float = 0.7,
    ):
        GeminiClient.validate_model_id(model)
        if isinstance(thinking_budget, bool) or not isinstance(thinking_budget, int) or thinking_budget < 0:
            raise ValueError(f"thinking_budget must be an int >= 0, got {thinking_budget!r}")
        if isinstance(num_judges, bool) or not isinstance(num_judges, int) or num_judges < 1:
            raise ValueError(f"num_judges must be an int >= 1, got {num_judges!r}")
        if (
            isinstance(judge_timeout, bool)
            or not isinstance(judge_timeout, (int, float))
            or not math.isfinite(judge_timeout)
            or judge_timeout <= 0
        ):
            raise ValueError(f"judge_timeout must be a finite number > 0, got {judge_timeout!r}")
        if (
            isinstance(base_temperature, bool)
            or not isinstance(base_temperature, (int, float))
            or not math.isfinite(base_temperature)
        ):
            raise ValueError(f"base_temperature must be a finite number, got {base_temperature!r}")

        self.client = client or GeminiClient()
        self.model = model
        self.thinking_budget = thinking_budget
        self.num_judges = num_judges
        self.judge_timeout = float(judge_timeout)
        self.base_temperature = float(base_temperature)

    @staticmethod
    def _is_image_file(path: str) -> bool:
        return is_image_file(path)

    def build_cropped_comb_judge_prompt(
        self,
        field_name: str,
        candidate_text: str,
        judge_id: str,
    ) -> Tuple[str, str]:
        """Constructs adversarial forensic audit prompt for a cropped segmented comb field."""
        system_instruction = (
            f"You are an Adversarial Forensic Judge auditing a segmented comb field transcription.\n"
            f"Target Field: {field_name}\n"
            f"Candidate Value to Audit: {candidate_text}\n\n"
            f"AUDIT PROTOCOL (EXECUTE STEP-BY-STEP IN YOUR THINKING PROCESS):\n"
            f"1. Blind Independent Tracing: First, look ONLY at the cropped image and mentally trace the pen strokes independently from left to right. Do NOT anchor to or assume the candidate value '{candidate_text}' is correct.\n"
            f"2. Grid Alignment & Tick Mark Mapping: Identify where repeating pre-printed baseline ticks and vertical dividers are located along the cell boundaries.\n"
            f"3. Conflation Falsification Check: Compare your independent ink tracing against candidate '{candidate_text}'. Specifically test whether any candidate character relies on an intersecting baseline tick or vertical divider to justify its identity:\n"
            f"   - Is a candidate '4' actually an open counter-clockwise curved 'C' (or 'c') that merely touched a baseline tick mark?\n"
            f"   - Is a candidate 'a', 'd', or 'q' actually an isolated oval loop 'o' (or '0') that intersected a vertical divider or tick?\n"
            f"   - Is a candidate 'H' actually two strokes, or an 'I'/'1' touching a cell wall?\n"
            f"   - Is a candidate '8' or 'B' an open loop (such as '3' or 'C') touching a cell border?\n"
            f"4. Adversarial Overrule: If the candidate value incorporated any pre-printed template mark into character identity, you MUST set audit_verdict to 'OVERTURNED', describe the falsification in conflated_slots and forensic_notes, and output the true ink-only transcription in final_verified_text.\n"
            f"5. Confirmation: If and only if the candidate value factually matches the true pen ink strokes without conflating template marks, set audit_verdict to 'CONFIRMED'.\n\n"
            f"Output valid JSON conforming to this schema:\n"
            f"{{\n"
            f'  "audit_verdict": "CONFIRMED" | "OVERTURNED",\n'
            f'  "conflated_slots": [\n'
            f"    {{\n"
            f'      "slot_index": <int>,\n'
            f'      "candidate_char": "<char>",\n'
            f'      "falsification_reason": "<explanation of conflation with tick/comb>",\n'
            f'      "corrected_char": "<char>"\n'
            f"    }}\n"
            f"  ],\n"
            f'  "final_verified_text": "<string>",\n'
            f'  "confidence_score": <float 0.0-1.0>,\n'
            f'  "forensic_notes": "<string>"\n'
            f"}}"
        )

        prompt = (
            f"JUDGE ID: {judge_id}\n\n"
            f"Audit the candidate value '{candidate_text}' for field '{field_name}' against the attached cropped comb image.\n"
            f"Return valid JSON conforming to the audit schema."
        )
        return system_instruction, prompt

    def build_judge_prompt(
        self,
        rubric: RubricSpec,
        candidate_extraction: Dict[str, Any],
        judge_id: str,
    ) -> Tuple[str, str]:
        """Constructs the system instruction and prompt for an independent LLM judge."""
        system_instruction = (
            f"You are an expert, meticulous LLM Judge evaluating an extracted JSON payload against a source document (PDF or image).\n"
            f"Document Type: {rubric.document_type}\n"
            f"Rubric Version: {rubric.rubric_version}\n\n"
            f"Your Core Duties:\n"
            f"1. Syntactic Verification: Check if candidate values satisfy type, regex patterns, token count, and required constraints.\n"
            f"2. Semantic Grounding & Adversarial Forensic Verification: Deeply inspect the source visual document/image (including form structures, table grids, checkboxes, handwritten notes/cursive, and strike-through corrections) to confirm that the extracted value factually matches the document without hallucination, transposition, field mix-up, or misattribution.\n"
            f"   - Adversarial Forensic Protocol for Form Fields with Comb Ticks or Segmented Boxes:\n"
            f"     Act as an Adversarial Forensic Judge specializing in document transcription verification to falsify potential extraction errors caused by template-ink conflation. Perform this step-by-step in your thinking process:\n"
            f"     a. Template Baseline Mapping: Identify repeating pre-printed elements (box borders, baseline ticks, comb dividers) and note the exact periodic intervals/spacing along the baseline or grid.\n"
            f"     b. Forensic Stroke Isolation: Mentally subtract all pre-printed template lines from the image. For every character where an ascender, descender, or vertical stem aligns with a known template tick interval, perform a stroke continuity test: does the stroke exhibit genuine pen ink characteristics (natural curvature, consistent ink saturation, pen pressure variations), or does the alleged stroke segment directly overlap the rigid, pre-printed template mark?\n"
            f"     c. Conflation Falsification Check: Specifically test whether the candidate character is an optical artifact of a simpler glyph touching a printed mark (e.g., is an alleged 'a' actually an 'o' touching a baseline tick? Is an alleged '4' actually a 'C' or 'L' touching a vertical comb tick? Is an alleged 'd' or 'q' actually an 'o' intersecting a vertical divider? Is an alleged 'H' actually two characters or an 'I'/'1' touching a divider? Is an alleged 'B' or '8' an open loop touching a cell wall?).\n"
            f"     d. Verdict Determination & Overturn: If any character in the candidate extraction relies on a pre-printed form mark to justify its classification, you MUST set grounding_check to 'FAIL', verdict to 'FAIL', assign failure_mode 'TEMPLATE_INK_CONFLATION', describe the falsification in justification, and output the true ink-only value in proposed_correction.\n"
            f"   - Format Normalization: Standard format normalization required by the rubric (e.g. converting raw or handwritten dates like '2 3 1944' or '2/3/1944' into the required rubric format '02/03/1944' or 'YYYY-MM-DD', trimming whitespace, standardizing delimiters) is EXPECTED and must PASS semantic grounding.\n"
            f"3. Consistency Requirement: If your reasoning confirms that the candidate value is correct according to the rubric format, or if your proposed correction would be identical/equivalent to the candidate extraction, your verdict MUST be 'PASS' and proposed_correction MUST be null.\n\n"
            f"For every evaluated field, produce:\n"
            f"- field_name: Target attribute name.\n"
            f"- syntactic_check: 'PASS' or 'FAIL'.\n"
            f"- grounding_check: 'PASS' or 'FAIL'.\n"
            f"- verdict: 'PASS' if and only if both syntactic and grounding checks pass; otherwise 'FAIL'.\n"
            f"- failure_mode: 'NONE' if PASS, or one of the rubric failure modes / ['FORMAT_MISMATCH', 'MISSING_VALUE', 'HALLUCINATION', 'WRONG_ENTITY', 'UNREADABLE_SOURCE', 'TEMPLATE_INK_CONFLATION', 'ILLEGIBLE_HANDWRITING', 'CHECKBOX_MISINTERPRETED', 'HANDWRITTEN_CORRECTION_IGNORED'].\n"
            f"- justification: Concise reasoning citing exact page number, section, checkbox state, or handwritten line from the document.\n"
            f"- proposed_correction: The actual correct value from the document ONLY if candidate was marked FAIL and differs from candidate value; otherwise null if PASS.\n\n"
            f"Output must be a valid JSON object containing an 'evaluations' list of objects conforming to the schema."
        )

        criteria_dump = [
            {
                "field_name": c.field_name,
                "syntactic_rules": c.syntactic_rules.to_prompt_dict(),
                "semantic_grounding_rules": c.semantic_grounding_rules.to_dict(),
            }
            for c in rubric.extraction_criteria
        ]

        prompt = (
            f"JUDGE ID: {judge_id}\n\n"
            f"--- VERIFICATION RUBRIC ---\n"
            f"{json.dumps(criteria_dump, indent=2)}\n\n"
            f"--- CANDIDATE EXTRACTION TO EVALUATE ---\n"
            f"{json.dumps(candidate_extraction, indent=2)}\n\n"
            f"Evaluate every field in the candidate extraction against the attached document and rubric rules.\n"
            f"Return JSON format: {{\"evaluations\": [...]}}"
        )

        return system_instruction, prompt

    async def _precompute_comb_crops_async(
        self,
        target_path: str,
        rubric: RubricSpec,
        candidate_extraction: Dict[str, Any],
    ) -> Dict[str, str]:
        """Decodes image and computes filtered PNG base64 crops once for all comb fields."""
        if not self._is_image_file(target_path):
            return {}
        comb_fields = [c for c in rubric.extraction_criteria if c.is_comb_field]
        if not comb_fields:
            return {}

        try:
            full_img = await asyncio.to_thread(load_image, target_path)
        except Exception as exc:
            logger.warning("Judge Panel: failed to load image for comb crop audit: %s", exc)
            return {}

        auto_rois: Optional[List[Tuple[float, float, float, float]]] = None
        auto_roi_idx = 0
        crops: Dict[str, str] = {}

        for cf in comb_fields:
            bbox = cf.resolved_bounding_box
            if not bbox:
                if auto_rois is None:
                    try:
                        auto_rois = await asyncio.to_thread(auto_detect_comb_rois, full_img)
                    except Exception:
                        auto_rois = []
                if auto_roi_idx < len(auto_rois):
                    bbox = auto_rois[auto_roi_idx]
                    auto_roi_idx += 1
                else:
                    logger.warning(
                        "Judge Panel: skipping comb crop audit for '%s' "
                        "(no unique auto-detected comb ROI available; detected=%d).",
                        cf.field_name,
                        len(auto_rois),
                    )
                    continue

            if candidate_extraction.get(cf.field_name) is None:
                continue

            try:
                crop_bytes = await asyncio.to_thread(prepare_crop_payload, full_img, bbox)
                crops[cf.field_name] = base64.b64encode(crop_bytes).decode("utf-8")
            except Exception as exc:
                logger.warning("Comb crop preparation failed for '%s': %s", cf.field_name, exc)

        return crops

    @staticmethod
    def _apply_comb_audit_result(
        evaluations: List[JudgeEvaluation],
        field_name: str,
        cand_val: Any,
        audit_raw: Dict[str, Any],
    ) -> None:
        if not isinstance(audit_raw, dict):
            return
        audit_verdict = str(audit_raw.get("audit_verdict") or "").strip().upper()
        final_text = audit_raw.get("final_verified_text")
        notes_raw = audit_raw.get("forensic_notes")
        forensic_notes = str(notes_raw) if notes_raw is not None else ""

        matching_evals = [e for e in evaluations if e.field_name == field_name]

        if audit_verdict == "OVERTURNED":
            if not matching_evals:
                created = JudgeEvaluation(
                    field_name=field_name,
                    syntactic_check=CheckResult.FAIL,
                    grounding_check=CheckResult.FAIL,
                    verdict=CheckResult.FAIL,
                    failure_mode=FailureMode.TEMPLATE_INK_CONFLATION.value,
                    justification="",
                    proposed_correction=None,
                )
                evaluations.append(created)
                matching_evals = [created]
            note = (
                forensic_notes
                or f"Forensic comb audit overturned candidate '{cand_val}': conflated comb lines/tick marks with pen strokes."
            )
            for matching_eval in matching_evals:
                matching_eval.grounding_check = CheckResult.FAIL
                matching_eval.verdict = CheckResult.FAIL
                matching_eval.failure_mode = FailureMode.TEMPLATE_INK_CONFLATION.value
                matching_eval.justification = note
                matching_eval.proposed_correction = final_text
            return

        if audit_verdict == "CONFIRMED" and matching_evals:
            for matching_eval in matching_evals:
                if matching_eval.failure_mode == FailureMode.TEMPLATE_INK_CONFLATION.value:
                    matching_eval.grounding_check = CheckResult.PASS
                    if matching_eval.syntactic_check == CheckResult.PASS:
                        matching_eval.verdict = CheckResult.PASS
                        matching_eval.failure_mode = FailureMode.NONE.value
                    else:
                        matching_eval.verdict = CheckResult.FAIL
                        matching_eval.failure_mode = FailureMode.FORMAT_MISMATCH.value
                    matching_eval.proposed_correction = None
                if forensic_notes and not matching_eval.justification:
                    matching_eval.justification = forensic_notes

    async def _audit_comb_fields_async(
        self,
        judge_id: str,
        temperature: float,
        evaluations: List[JudgeEvaluation],
        candidate_extraction: Dict[str, Any],
        comb_crops: Dict[str, str],
    ) -> None:
        for field_name, crop_b64 in comb_crops.items():
            cand_val = candidate_extraction.get(field_name)
            if cand_val is None:
                continue
            try:
                crop_sys, crop_prompt = self.build_cropped_comb_judge_prompt(
                    field_name=field_name,
                    candidate_text=str(cand_val),
                    judge_id=judge_id,
                )
                logger.info(
                    "Judge Panel: %s running comb crop audit on field '%s' (candidate='%s')",
                    judge_id,
                    field_name,
                    cand_val,
                )
                audit_raw = await asyncio.wait_for(
                    self.client.generate_content_async(
                        model=self.model,
                        system_instruction=crop_sys,
                        prompt=crop_prompt,
                        document_b64=crop_b64,
                        mime_type="image/png",
                        thinking_budget=self.thinking_budget,
                        temperature=temperature,
                        response_json=True,
                    ),
                    timeout=self.judge_timeout,
                )
                self._apply_comb_audit_result(evaluations, field_name, cand_val, audit_raw)
            except Exception as exc:
                logger.warning(
                    "Comb crop audit failed for judge %s on '%s': %s",
                    judge_id,
                    field_name,
                    exc,
                )

    async def evaluate_single_judge(
        self,
        judge_idx: int,
        document_path: Optional[str] = None,
        rubric: Optional[RubricSpec] = None,
        candidate_extraction: Optional[Dict[str, Any]] = None,
        pdf_path: Optional[str] = None,
        document_b64: Optional[str] = None,
        mime_type: Optional[str] = None,
        precomputed_comb_crops: Optional[Dict[str, str]] = None,
    ) -> JudgeReport:
        """Executes a single judge evaluation with thinking tokens and timeouts."""
        target_path = document_path or pdf_path
        if not target_path:
            raise ValueError("document_path or pdf_path must be provided")
        if rubric is None or candidate_extraction is None:
            raise ValueError("rubric and candidate_extraction must be provided")

        judge_id = f"judge_{judge_idx + 1}"
        start_time = time.monotonic()

        # Slight temperature variation for sample diversity across judges
        temperature = max(0.2, min(0.9, self.base_temperature + (judge_idx - 2) * 0.05))

        system_instruction, prompt = self.build_judge_prompt(
            rubric=rubric,
            candidate_extraction=candidate_extraction,
            judge_id=judge_id,
        )

        doc_kwargs: Dict[str, Any] = (
            {"document_b64": document_b64, "mime_type": mime_type}
            if document_b64 is not None
            else {"document_path": target_path}
        )

        try:
            raw_response = await asyncio.wait_for(
                self.client.generate_content_async(
                    model=self.model,
                    system_instruction=system_instruction,
                    prompt=prompt,
                    thinking_budget=self.thinking_budget,
                    temperature=temperature,
                    response_json=True,
                    **doc_kwargs,
                ),
                timeout=self.judge_timeout,
            )

            eval_list_raw = raw_response.get("evaluations", [])
            if not isinstance(eval_list_raw, list):
                raise ValueError(
                    f"Expected list for 'evaluations' in judge response, got {type(eval_list_raw).__name__}"
                )

            evaluations = [JudgeEvaluation.from_dict(item) for item in eval_list_raw]

            comb_crops = (
                precomputed_comb_crops
                if precomputed_comb_crops is not None
                else await self._precompute_comb_crops_async(
                    target_path, rubric, candidate_extraction
                )
            )
            if comb_crops:
                await self._audit_comb_fields_async(
                    judge_id=judge_id,
                    temperature=temperature,
                    evaluations=evaluations,
                    candidate_extraction=candidate_extraction,
                    comb_crops=comb_crops,
                )

            exec_time = time.monotonic() - start_time

            logger.info(
                "Judge Panel: %s completed in %.2fs (%d fields evaluated)",
                judge_id,
                exec_time,
                len(evaluations),
            )

            return JudgeReport(
                judge_id=judge_id,
                model_name=self.model,
                thinking_budget=self.thinking_budget,
                evaluations=evaluations,
                raw_response=json.dumps(raw_response),
                execution_time_seconds=exec_time,
                error=None,
            )

        except Exception as exc:
            exec_time = time.monotonic() - start_time
            error_msg = (
                f"Judge {judge_id} timed out after {self.judge_timeout}s"
                if isinstance(exc, asyncio.TimeoutError)
                else f"Judge {judge_id} encountered exception: {exc}"
            )
            logger.error(error_msg)
            return JudgeReport(
                judge_id=judge_id,
                model_name=self.model,
                thinking_budget=self.thinking_budget,
                evaluations=[],
                execution_time_seconds=exec_time,
                error=error_msg,
            )

    async def evaluate_panel_async(
        self,
        document_path: Optional[str] = None,
        rubric: Optional[RubricSpec] = None,
        candidate_extraction: Optional[Dict[str, Any]] = None,
        pdf_path: Optional[str] = None,
        document_b64: Optional[str] = None,
        mime_type: Optional[str] = None,
    ) -> List[JudgeReport]:
        """Runs all configured judge instances concurrently using asyncio.gather."""
        target_path = document_path or pdf_path
        if not target_path:
            raise ValueError("document_path or pdf_path must be provided")
        if rubric is None or candidate_extraction is None:
            raise ValueError("rubric and candidate_extraction must be provided")

        if document_b64 is None and isinstance(self.client, GeminiClient):
            document_b64, mime_type = await asyncio.to_thread(
                self.client.encode_document, target_path
            )

        precomputed_crops = await self._precompute_comb_crops_async(
            target_path, rubric, candidate_extraction
        )

        logger.info(
            "Judge Panel: Launching %d parallel judges (model=%s, thinking_budget=%d)...",
            self.num_judges,
            self.model,
            self.thinking_budget,
        )

        tasks = [
            self.evaluate_single_judge(
                judge_idx=i,
                document_path=target_path,
                rubric=rubric,
                candidate_extraction=candidate_extraction,
                document_b64=document_b64,
                mime_type=mime_type,
                precomputed_comb_crops=precomputed_crops,
            )
            for i in range(self.num_judges)
        ]

        reports = await asyncio.gather(*tasks)
        return list(reports)

    def evaluate_panel(
        self,
        document_path: Optional[str] = None,
        rubric: Optional[RubricSpec] = None,
        candidate_extraction: Optional[Dict[str, Any]] = None,
        pdf_path: Optional[str] = None,
    ) -> List[JudgeReport]:
        """Synchronous entry point for Stage 2 panel evaluation."""
        return asyncio.run(
            self.evaluate_panel_async(
                document_path=document_path or pdf_path,
                rubric=rubric,
                candidate_extraction=candidate_extraction,
            )
        )
