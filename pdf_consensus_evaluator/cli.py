"""Command-line interface for Multi-Agent PDF Extraction and Consensus Evaluator."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import tempfile
from typing import Any, Dict, Optional

from pdf_consensus_evaluator.gemini_client import GeminiClient

from pdf_consensus_evaluator.models import (
    DEFAULT_MODEL,
    DEFAULT_THINKING_BUDGET,
    PipelineReport,
    RubricSpec,
)
from pdf_consensus_evaluator.pipeline import ExtractionConsensusPipeline


def setup_logging(verbose: bool = False) -> None:
    """Configures structured console logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def add_common_cli_args(parser: argparse.ArgumentParser) -> None:
    """Registers CLI arguments shared between pdf-consensus-eval and evaluate_candidate."""
    parser.add_argument(
        "--document",
        "--pdf",
        "--image",
        dest="document",
        type=str,
        required=True,
        help="Path to the input document (PDF, JPEG, PNG, WebP, etc.)",
    )
    parser.add_argument(
        "--rubric",
        type=str,
        required=True,
        help="Path to the JSON rubric specification file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save the output JSON report",
    )
    parser.add_argument(
        "--dashboard",
        type=str,
        default=None,
        help="Path to generate self-contained HTML UI Dashboard (defaults to <output_stem>_dashboard.html or dashboard.html)",
    )
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Disable automatic HTML UI Dashboard generation",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Gemini API Key (or set GEMINI_API_KEY environment variable)",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Model for judge panel (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=DEFAULT_THINKING_BUDGET,
        help=f"Reasoning budget token count for judges (default: {DEFAULT_THINKING_BUDGET})",
    )
    parser.add_argument(
        "--num-judges",
        type=int,
        default=5,
        help="Number of concurrent judges in panel (default: 5)",
    )
    parser.add_argument(
        "--min-pass-ratio",
        type=float,
        default=0.8,
        help="Minimum agreement ratio for auto-accept (default: 0.8)",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable detailed debug logging",
    )


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Agent Document/PDF Extraction & Consensus Evaluator with LLM Judges"
    )
    add_common_cli_args(parser)
    parser.add_argument(
        "--candidate-json",
        type=str,
        default=None,
        help="Optional path to pre-extracted candidate JSON to evaluate",
    )
    parser.add_argument(
        "--extractor-model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Model for primary extraction (default: {DEFAULT_MODEL})",
    )
    return parser.parse_args(args)


def validate_cli_args(args: argparse.Namespace, logger: logging.Logger) -> bool:
    """Validates numeric bounds, credentials override, and input file paths."""
    if args.num_judges < 1:
        logger.error("--num-judges must be >= 1, got %d", args.num_judges)
        return False
    if args.thinking_budget < 0:
        logger.error("--thinking-budget must be >= 0, got %d", args.thinking_budget)
        return False
    if not math.isfinite(args.min_pass_ratio) or not (0.0 <= args.min_pass_ratio <= 1.0):
        logger.error(
            "--min-pass-ratio must be a finite float in [0.0, 1.0], got %r",
            args.min_pass_ratio,
        )
        return False
    if args.api_key is not None and not args.api_key.strip():
        logger.error("Explicit --api-key must be a non-empty string.")
        return False
    for flag_name, attr_name in (
        ("--extractor-model", "extractor_model"),
        ("--judge-model", "judge_model"),
    ):
        model_val = getattr(args, attr_name, None)
        if model_val is not None:
            try:
                GeminiClient.validate_model_id(model_val)
            except ValueError as exc:
                logger.error("Invalid %s: %s", flag_name, exc)
                return False
    if args.output is not None and not args.output.strip():
        logger.error("Explicit --output must be a non-empty path.")
        return False
    if args.dashboard is not None and not args.dashboard.strip():
        logger.error("Explicit --dashboard must be a non-empty path.")
        return False
    if not os.path.isfile(args.document):
        logger.error("Document file not found or is not a file: %s", args.document)
        return False
    if not os.path.isfile(args.rubric):
        logger.error("Rubric file not found or is not a file: %s", args.rubric)
        return False
    if args.candidate_json is not None and not os.path.isfile(args.candidate_json):
        logger.error(
            "Candidate JSON file not found or is not a file: %s", args.candidate_json
        )
        return False
    return True


def load_candidate_json(filepath: str) -> Dict[str, Any]:
    """Loads and validates a candidate extraction JSON object (supports UTF-8 BOM)."""
    with open(filepath, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(
            f"Candidate JSON must be an object (dict), got {type(data).__name__}"
        )
    return data


def resolve_dashboard_path(args: argparse.Namespace) -> Optional[str]:
    """Determines the dashboard output path unless disabled via --no-dashboard."""
    if args.no_dashboard:
        return None
    if args.dashboard:
        return args.dashboard
    if args.output:
        return f"{args.output.removesuffix('.json')}_dashboard.html"
    return "dashboard.html"


def write_report_and_dashboard(
    report: PipelineReport,
    args: argparse.Namespace,
    rubric: RubricSpec,
    logger: logging.Logger,
) -> bool:
    """Writes JSON report (file or stdout) and optional HTML dashboard."""
    json_output = report.to_json(indent=2)

    if args.output:
        try:
            out_abs = os.path.abspath(args.output)
            output_dir = os.path.dirname(out_abs)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(prefix=".report_", suffix=".tmp", dir=output_dir)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(json_output)
                os.replace(tmp_path, out_abs)
            except BaseException:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
            logger.info("Report successfully saved to: %s", args.output)
        except Exception as e:
            logger.error("Failed to write output report: %s", e)
            return False
    else:
        print(json_output)

    dashboard_path = resolve_dashboard_path(args)
    if dashboard_path:
        try:
            from pdf_consensus_evaluator.dashboard_generator import generate_dashboard_html

            generate_dashboard_html(
                report=report,
                document_path=args.document,
                rubric=rubric,
                output_html_path=dashboard_path,
                api_key=args.api_key,
            )
            logger.info("Interactive UI Dashboard saved to: %s", dashboard_path)
        except Exception as e:
            logger.error("Failed to generate dashboard HTML: %s", e)
            return False

    return True


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.verbose)
    logger = logging.getLogger("pdf_consensus_evaluator.cli")

    if not validate_cli_args(args, logger):
        return 1

    try:
        rubric = RubricSpec.from_json_file(args.rubric)
    except Exception as e:
        logger.error("Failed to parse rubric file: %s", e)
        return 1

    candidate_data = None
    if args.candidate_json:
        try:
            candidate_data = load_candidate_json(args.candidate_json)
        except Exception as e:
            logger.error("Failed to parse candidate JSON file: %s", e)
            return 1

    try:
        pipeline = ExtractionConsensusPipeline(
            api_key=args.api_key,
            extractor_model=args.extractor_model,
            judge_model=args.judge_model,
            thinking_budget=args.thinking_budget,
            num_judges=args.num_judges,
            min_pass_ratio=args.min_pass_ratio,
        )
        report = pipeline.run(
            document_path=args.document,
            rubric=rubric,
            candidate_extraction=candidate_data,
        )
    except Exception as e:
        logger.error("Pipeline execution failed: %s", e, exc_info=args.verbose)
        return 1

    if not write_report_and_dashboard(report, args, rubric, logger):
        return 1

    # Write summary to stderr when report JSON is written to stdout so piping (`| jq`) stays valid
    summary_stream = sys.stdout if args.output else sys.stderr
    print("\n--- Pipeline Summary ---", file=summary_stream)
    print(f"Document Type:      {report.document_type}", file=summary_stream)
    print(f"Rubric Version:     {report.rubric_version}", file=summary_stream)
    print(f"Total Fields:       {report.total_fields}", file=summary_stream)
    print(f"Accepted Fields:    {report.accepted_field_count}", file=summary_stream)
    print(f"Contested Fields:   {report.contested_field_count}", file=summary_stream)
    print(f"Rejected Fields:    {report.rejected_field_count}", file=summary_stream)
    print("------------------------\n", file=summary_stream)

    return 0


if __name__ == "__main__":
    sys.exit(main())
