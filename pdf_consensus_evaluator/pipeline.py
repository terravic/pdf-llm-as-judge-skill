"""Pipeline Orchestrator coordinating Extraction, Judge Panel, and Consensus Engine."""

from __future__ import annotations

import asyncio
import logging
import math
import os
from typing import Any, Dict, Optional

from pdf_consensus_evaluator.gemini_client import GeminiClient
from pdf_consensus_evaluator.models import (
    DEFAULT_MODEL,
    DEFAULT_THINKING_BUDGET,
    PipelineReport,
    RubricSpec,
)
from pdf_consensus_evaluator.stage1_extractor import Stage1Extractor
from pdf_consensus_evaluator.stage2_judge_panel import Stage2JudgePanel
from pdf_consensus_evaluator.stage3_consensus import ConsensusEngine

logger = logging.getLogger("pdf_consensus_evaluator.pipeline")


class ExtractionConsensusPipeline:
    """End-to-end orchestrator for Multi-Agent PDF Extraction and Consensus Evaluation."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        extractor_model: str = DEFAULT_MODEL,
        judge_model: str = DEFAULT_MODEL,
        thinking_budget: int = DEFAULT_THINKING_BUDGET,
        num_judges: int = 5,
        judge_timeout: float = 90.0,
        min_pass_ratio: float = 0.8,
    ):
        if (
            isinstance(judge_timeout, bool)
            or not isinstance(judge_timeout, (int, float))
            or not math.isfinite(judge_timeout)
            or judge_timeout <= 0
        ):
            raise ValueError(f"judge_timeout must be a finite number > 0, got {judge_timeout!r}")
        # Cap underlying HTTP timeout to judge_timeout so worker threads don't outlive wait_for
        self.client = GeminiClient(api_key=api_key, timeout=min(60.0, float(judge_timeout)))
        self.stage1 = Stage1Extractor(client=self.client, model=extractor_model)
        self.stage2 = Stage2JudgePanel(
            client=self.client,
            model=judge_model,
            thinking_budget=thinking_budget,
            num_judges=num_judges,
            judge_timeout=judge_timeout,
        )
        self.stage3 = ConsensusEngine(min_pass_ratio=min_pass_ratio)

    async def run_async(
        self,
        document_path: Optional[str] = None,
        rubric: Optional[RubricSpec] = None,
        candidate_extraction: Optional[Dict[str, Any]] = None,
        pdf_path: Optional[str] = None,
    ) -> PipelineReport:
        """Asynchronously executes the end-to-end pipeline."""
        target_path = document_path or pdf_path
        if not target_path:
            raise ValueError("document_path or pdf_path must be provided")
        if rubric is None:
            raise ValueError("rubric must be provided")

        if not os.path.exists(target_path):
            raise FileNotFoundError(f"Source document not found: {target_path}")
        if not os.path.isfile(target_path):
            raise IsADirectoryError(f"Source document path is not a regular file: {target_path}")
        if candidate_extraction is not None and not isinstance(candidate_extraction, dict):
            raise ValueError(
                f"candidate_extraction must be a JSON object (dict), got {type(candidate_extraction).__name__}"
            )

        doc_b64, mime_type = await asyncio.to_thread(
            self.client.encode_document, target_path
        )

        if candidate_extraction is None:
            logger.info("Executing Primary Multimodal Extraction on %s...", target_path)
            candidate = await self.stage1.extract_async(
                document_path=target_path,
                rubric=rubric,
                document_b64=doc_b64,
                mime_type=mime_type,
            )
        else:
            logger.info("Using provided candidate extraction payload.")
            candidate = candidate_extraction

        logger.info("Executing Parallel %dx Thinking Judge Panel...", self.stage2.num_judges)
        judge_reports = await self.stage2.evaluate_panel_async(
            document_path=target_path,
            rubric=rubric,
            candidate_extraction=candidate,
            document_b64=doc_b64,
            mime_type=mime_type,
        )

        logger.info("Executing Deterministic Consensus Aggregation & Routing...")
        report = self.stage3.aggregate(
            rubric=rubric,
            candidate_extraction=candidate,
            judge_reports=judge_reports,
            extractor_model=self.stage1.model,
            judge_model=self.stage2.model,
            thinking_budget=self.stage2.thinking_budget,
        )

        logger.info(
            "Pipeline completed: %d total fields, %d accepted, %d contested, %d rejected.",
            report.total_fields,
            report.accepted_field_count,
            report.contested_field_count,
            report.rejected_field_count,
        )

        return report

    def run(
        self,
        document_path: Optional[str] = None,
        rubric: Optional[RubricSpec] = None,
        candidate_extraction: Optional[Dict[str, Any]] = None,
        pdf_path: Optional[str] = None,
    ) -> PipelineReport:
        """Synchronous wrapper for pipeline execution."""
        return asyncio.run(
            self.run_async(
                document_path=document_path or pdf_path,
                rubric=rubric,
                candidate_extraction=candidate_extraction,
            )
        )
