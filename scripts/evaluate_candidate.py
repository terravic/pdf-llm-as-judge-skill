"""Evaluation-only script running 5x Judge Panel and Consensus Engine on candidate JSON."""

import argparse
import logging
import os
import sys
from pathlib import Path

# Ensure root directory is in python path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from pdf_consensus_evaluator.cli import (
    load_candidate_json,
    resolve_dashboard_path,
    validate_cli_args,
)
from pdf_consensus_evaluator.models import RubricSpec
from pdf_consensus_evaluator.pipeline import ExtractionConsensusPipeline


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate Candidate Extraction against Source Document/PDF and Rubric using 5x Judge Panel"
    )
    parser.add_argument(
        "--document",
        "--pdf",
        "--image",
        dest="document",
        type=str,
        required=True,
        help="Path to source document (PDF, JPEG, PNG, WebP, etc.)",
    )
    parser.add_argument("--rubric", type=str, required=True, help="Path to rubric JSON")
    parser.add_argument(
        "--candidate-json",
        type=str,
        required=True,
        help="Path to candidate extraction JSON",
    )
    parser.add_argument("--output", type=str, default=None, help="Output report path")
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
    parser.add_argument("--api-key", type=str, default=None, help="Gemini API Key")
    parser.add_argument(
        "--judge-model",
        type=str,
        default="gemini-3.8-flash",
        help="Judge model (default: gemini-3.8-flash)",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=2048,
        help="Thinking tokens budget (default: 2048)",
    )
    parser.add_argument(
        "--num-judges",
        type=int,
        default=5,
        help="Number of concurrent judges (default: 5)",
    )
    parser.add_argument(
        "--min-pass-ratio",
        type=float,
        default=0.8,
        help="Minimum agreement ratio for auto-accept (default: 0.8)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
    )
    logger = logging.getLogger("evaluate_candidate")

    if not validate_cli_args(args, logger):
        return 1

    try:
        rubric = RubricSpec.from_json_file(args.rubric)
    except Exception as e:
        logger.error("Failed to parse rubric file: %s", e)
        return 1

    try:
        candidate_data = load_candidate_json(args.candidate_json)
    except Exception as e:
        logger.error("Failed to parse candidate JSON file: %s", e)
        return 1

    try:
        pipeline = ExtractionConsensusPipeline(
            api_key=args.api_key,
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

    json_str = report.to_json(indent=2)
    if args.output:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(json_str)
            logger.info("Evaluation report saved to: %s", args.output)
        except Exception as e:
            logger.error("Failed to write output report: %s", e)
            return 1
    else:
        print(json_str)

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
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
