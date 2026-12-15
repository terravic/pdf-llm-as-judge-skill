"""Evaluation-only script running 5x Judge Panel and Consensus Engine on candidate JSON."""

import argparse
import logging
import sys
from pathlib import Path

# Ensure root directory is in python path
root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))

from pdf_consensus_evaluator.cli import (
    add_common_cli_args,
    load_candidate_json,
    setup_logging,
    validate_cli_args,
    write_report_and_dashboard,
)
from pdf_consensus_evaluator.models import RubricSpec
from pdf_consensus_evaluator.pipeline import ExtractionConsensusPipeline


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate Candidate Extraction against Source Document/PDF and Rubric using 5x Judge Panel"
    )
    add_common_cli_args(parser)
    parser.add_argument(
        "--candidate-json",
        type=str,
        required=True,
        help="Path to candidate extraction JSON",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    setup_logging(args.verbose)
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

    if not write_report_and_dashboard(report, args, rubric, logger):
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
