"""Tests for Targeted ROI Cropping and Comb-Line Suppression Pipeline.

Validates:
1. utils.comb_filter: crop_field_roi, suppress_comb_lines, and prepare_crop_payload.
2. models: field_type and bounding_box support in FieldExtractionCriteria.
3. stage1_extractor: high-resolution cropped comb box prompt construction and targeted ROI intercept.
4. stage2_judge_panel: adversarial forensic comb crop audit prompt and candidate overturning.
"""

from __future__ import annotations

import asyncio
import io
from typing import Any, Dict, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
from PIL import Image
import pytest

from pdf_consensus_evaluator.models import (
    CheckResult,
    FieldExtractionCriteria,
    RubricSpec,
    SemanticGroundingRule,
    SyntacticRule,
)
from pdf_consensus_evaluator.stage1_extractor import Stage1Extractor
from pdf_consensus_evaluator.stage2_judge_panel import Stage2JudgePanel
from utils.comb_filter import (
    auto_detect_comb_rois,
    crop_field_roi,
    prepare_crop_payload,
    suppress_comb_lines,
    suppress_vertical_ticks,
)


def test_crop_field_roi_coordinates_and_padding():
    """Verifies that crop_field_roi correctly scales normalized coordinates with 3% padding."""
    # Create a 200x100 synthetic test image (H=200, W=100)
    img = Image.new("RGB", (100, 200), color=(255, 255, 255))
    
    # Target bbox: ymin=0.2, xmin=0.1, ymax=0.4, xmax=0.5
    # Box height = 0.2 (40 px), box width = 0.4 (40 px)
    # 3% padding: pad_y = 200 * 0.03 = 6 px, pad_x = 100 * 0.03 = 3 px
    cropped = crop_field_roi(img, (0.2, 0.1, 0.4, 0.5), padding_ratio=0.03)
    
    # Expected shape: (H, W, C) -> (52, 46, 3)
    assert cropped.shape[:2] == (52, 46)


def test_crop_field_roi_clips_at_boundaries():
    """Verifies that crop_field_roi clamps bounds to [0, W] and [0, H]."""
    img = Image.new("RGB", (100, 100), color=(255, 255, 255))
    cropped = crop_field_roi(img, (0.0, 0.0, 1.0, 1.0), padding_ratio=0.05)
    assert cropped.shape[:2] == (100, 100)


def test_suppress_comb_lines_bleaches_gray_ticks_and_preserves_blue_ink():
    """Verifies that suppress_comb_lines bleaches neutral gray ticks to 255 while preserving blue ink."""
    # Create 100x100 image
    arr = np.full((100, 100, 3), 255, dtype=np.uint8)
    
    # Draw gray tick mark: RGB [170, 170, 170] (low saturation, mid value)
    arr[40:60, 20:30] = [170, 170, 170]
    
    # Draw saturated blue ink: RGB [20, 50, 200] (high saturation, pen stroke)
    arr[40:60, 70:80] = [20, 50, 200]
    
    img = Image.fromarray(arr, "RGB")
    filtered = suppress_comb_lines(img, saturation_threshold=28, value_threshold=225)
    
    # Gray tick area should be bleached to background white (all 255)
    gray_tick_patch = filtered[40:60, 20:30]
    assert np.all(gray_tick_patch == 255), "Gray tick marks must be bleached to white (255)"
    
    # Blue ink area should preserve blue color and not be bleached to 255
    blue_patch = filtered[40:60, 70:80]
    assert not np.all(blue_patch == 255), "Blue pen ink must not be bleached"


def test_suppress_comb_lines_grayscale_mode():
    """Verifies that suppress_comb_lines handles grayscale images gracefully."""
    arr = np.full((50, 50), 200, dtype=np.uint8)
    img = Image.fromarray(arr, "L")
    filtered = suppress_comb_lines(img)
    assert filtered.shape[:2] == (50, 50)


def test_prepare_crop_payload_returns_valid_png_bytes(tmp_path):
    """Verifies that prepare_crop_payload crops, filters, and encodes to valid PNG bytes."""
    img_path = tmp_path / "crop_sample.png"
    img = Image.new("RGB", (200, 200), color=(255, 255, 255))
    img.save(img_path, format="PNG")

    png_bytes = prepare_crop_payload(img_path, (0.2, 0.2, 0.6, 0.6))
    assert isinstance(png_bytes, bytes)
    # PNG magic header
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    # Verify decoding
    with Image.open(io.BytesIO(png_bytes)) as decoded:
        assert decoded.format == "PNG"


def test_models_support_field_type_and_bounding_box():
    """Verifies that FieldExtractionCriteria deserializes field_type and bounding_box."""
    data = {
        "field_name": "patient_registration_id",
        "field_type": "segmented_comb_box",
        "bounding_box": [0.35, 0.68, 0.38, 0.88],
        "syntactic_rules": {
            "required": True,
            "type": "string",
            "format_regex": "^[A-Z0-9]{6}$",
        },
        "semantic_grounding_rules": {
            "source_section": "HEADER",
            "verification_criteria": "Extract 6-character registration ID from comb boxes.",
            "failure_modes": ["TEMPLATE_INK_CONFLATION"],
        },
    }
    
    crit = FieldExtractionCriteria.from_dict(data)
    assert crit.field_type == "segmented_comb_box"
    assert crit.bounding_box == (0.35, 0.68, 0.38, 0.88)
    assert crit.syntactic_rules.field_type == "segmented_comb_box"
    assert crit.syntactic_rules.bounding_box == (0.35, 0.68, 0.38, 0.88)


def test_stage1_comb_crop_prompt_construction():
    """Verifies that Stage 1 build_cropped_comb_prompt specifies slot-by-slot transcription."""
    extractor = Stage1Extractor()
    sys_prompt, user_prompt = extractor.build_cropped_comb_prompt("registration_id")
    
    assert "HIGH-RESOLUTION CROPPED form field" in sys_prompt
    assert "CURVATURE VS. TICKS" in sys_prompt
    assert "SLOT MAPPING" in sys_prompt
    assert "segmented_slots" in sys_prompt
    assert "extracted_text" in sys_prompt
    assert "registration_id" in user_prompt


def test_stage2_comb_crop_judge_prompt_construction():
    """Verifies that Stage 2 build_cropped_comb_judge_prompt contains adversarial audit rules."""
    panel = Stage2JudgePanel()
    sys_prompt, user_prompt = panel.build_cropped_comb_judge_prompt(
        field_name="registration_id",
        candidate_text="0397H4",
        judge_id="judge_1",
    )
    
    assert "Adversarial Forensic Judge" in sys_prompt
    assert "Grid Alignment & Tick Mark Mapping" in sys_prompt
    assert "Conflation Falsification Check" in sys_prompt
    assert "Adversarial Overrule" in sys_prompt
    assert "audit_verdict" in sys_prompt
    assert "OVERTURNED" in sys_prompt
    assert "final_verified_text" in sys_prompt
    assert "0397H4" in user_prompt
    assert "judge_1" in user_prompt


def test_stage2_judge_comb_audit_overturns_conflation(tmp_path):
    """Verifies that Stage 2 evaluate_single_judge executes the comb crop audit and overturns candidate."""
    img_path = tmp_path / "intake_comb.png"
    img = Image.new("RGB", (200, 200), color=(255, 255, 255))
    img.save(img_path, format="PNG")

    rubric = RubricSpec(
        rubric_version="1.0",
        document_type="IntakeForm",
        extraction_criteria=[
            FieldExtractionCriteria(
                field_name="registration_id",
                field_type="segmented_comb_box",
                bounding_box=(0.1, 0.1, 0.3, 0.5),
                syntactic_rules=SyntacticRule(required=True, type="string"),
                semantic_grounding_rules=SemanticGroundingRule(
                    source_section="HEADER",
                    verification_criteria="Registration ID",
                    failure_modes=["TEMPLATE_INK_CONFLATION"],
                ),
            )
        ],
    )

    # Candidate value was misread as 0397H4 (C touching tick was read as 4)
    candidate = {"registration_id": "0397H4"}

    # Mock GeminiClient
    mock_client = MagicMock()

    # First call: main document evaluation returns PASS initially
    main_eval_resp = {
        "evaluations": [
            {
                "field_name": "registration_id",
                "syntactic_check": "PASS",
                "grounding_check": "PASS",
                "verdict": "PASS",
                "failure_mode": "NONE",
                "justification": "Matches candidate",
                "proposed_correction": None,
            }
        ]
    }

    # Second call: comb crop audit returns OVERTURNED to 0397HC
    audit_resp = {
        "audit_verdict": "OVERTURNED",
        "conflated_slots": [
            {
                "slot_index": 5,
                "candidate_char": "4",
                "falsification_reason": "Letter C touches baseline tick mark, giving the illusion of a closed 4 stem",
                "corrected_char": "C",
            }
        ],
        "final_verified_text": "0397HC",
        "confidence_score": 0.98,
        "forensic_notes": "Forensic comb audit confirmed slot 6 is C touching vertical tick mark.",
    }

    mock_client.generate_content_async = AsyncMock(side_effect=[main_eval_resp, audit_resp])

    panel = Stage2JudgePanel(client=mock_client)
    report = asyncio.run(panel.evaluate_single_judge(
        judge_idx=0,
        document_path=str(img_path),
        rubric=rubric,
        candidate_extraction=candidate,
    ))

    assert len(report.evaluations) == 1
    reg_eval = report.evaluations[0]

    # Verify the candidate was overturned
    assert reg_eval.field_name == "registration_id"
    assert reg_eval.grounding_check == CheckResult.FAIL
    assert reg_eval.verdict == CheckResult.FAIL
    assert reg_eval.failure_mode == "TEMPLATE_INK_CONFLATION"
    assert reg_eval.proposed_correction == "0397HC"
    assert "Forensic comb audit" in reg_eval.justification


def test_stage1_extractor_comb_intercept(tmp_path):
    """Verifies that Stage 1 extract runs high-res comb crop extraction for segmented_comb_box fields."""
    img_path = tmp_path / "stage1_comb.png"
    img = Image.new("RGB", (200, 200), color=(255, 255, 255))
    img.save(img_path, format="PNG")

    rubric = RubricSpec(
        rubric_version="1.0",
        document_type="IntakeForm",
        extraction_criteria=[
            FieldExtractionCriteria(
                field_name="registration_id",
                field_type="segmented_comb_box",
                bounding_box=(0.1, 0.1, 0.3, 0.5),
                syntactic_rules=SyntacticRule(required=True, type="string"),
                semantic_grounding_rules=SemanticGroundingRule(
                    source_section="HEADER",
                    verification_criteria="Registration ID",
                ),
            )
        ],
    )

    mock_client = MagicMock()
    # Primary full-page extraction returns candidate with 0397H4
    primary_resp = {"registration_id": "0397H4"}
    # High-res comb crop extraction returns slot-level output with corrected text 0397HC
    crop_resp = {
        "segmented_slots": [
            {"slot_number": 1, "detected_character": "0", "stroke_confidence": "HIGH"},
            {"slot_number": 2, "detected_character": "3", "stroke_confidence": "HIGH"},
            {"slot_number": 3, "detected_character": "9", "stroke_confidence": "HIGH"},
            {"slot_number": 4, "detected_character": "7", "stroke_confidence": "HIGH"},
            {"slot_number": 5, "detected_character": "H", "stroke_confidence": "HIGH"},
            {"slot_number": 6, "detected_character": "C", "stroke_confidence": "HIGH"},
        ],
        "extracted_text": "0397HC",
    }
    mock_client.generate_content.side_effect = [primary_resp, crop_resp]

    extractor = Stage1Extractor(client=mock_client)
    candidate = extractor.extract(document_path=str(img_path), rubric=rubric)

    assert candidate["registration_id"] == "0397HC"
    assert mock_client.generate_content.call_count == 2


def test_suppress_vertical_ticks_black_ink():
    """Verifies that suppress_vertical_ticks bleaches thin vertical ticks on black ink while preserving curved strokes."""
    arr = np.full((100, 100, 3), 255, dtype=np.uint8)
    # Draw curved black ink stroke ('C' arc)
    for angle in np.linspace(-np.pi * 0.7, np.pi * 0.7, 50):
        y = int(50 + 20 * np.sin(angle))
        x = int(50 + 20 * np.cos(angle))
        arr[max(0, y - 1):min(100, y + 2), max(0, x - 1):min(100, x + 2)] = [30, 30, 30]

    # Draw thin vertical tick mark intersecting the bottom curve (width 2, height 20)
    arr[65:85, 55:57] = [40, 40, 40]

    cleaned = suppress_vertical_ticks(arr, min_tick_height=7, max_tick_width=2)

    # Tick mark area below the curve should be bleached to 255
    assert np.all(cleaned[75:85, 55:57] == 255), "Vertical tick mark must be bleached"
    # Back of the 'C' curve should remain dark ink
    assert np.any(cleaned[45:55, 65:75] < 100), "Curved ink stroke must be preserved"


def test_auto_detect_comb_rois_on_synthetic_form():
    """Verifies that auto_detect_comb_rois detects candidate comb box rows."""
    img = np.full((600, 800, 3), 255, dtype=np.uint8)
    # Draw baseline
    img[200:202, 250:550] = [50, 50, 50]
    # Draw periodic comb tick marks
    for x in range(250, 551, 50):
        img[180:200, x:x + 2] = [50, 50, 50]

    rois = auto_detect_comb_rois(img, min_width_ratio=0.08)
    assert len(rois) >= 1, "Should detect at least one comb ROI"
    ymin, xmin, ymax, xmax = rois[0]
    assert 0.25 <= ymin <= 0.35, f"ymin {ymin} should be near 0.30"
    assert 0.28 <= xmin <= 0.35, f"xmin {xmin} should be near 0.31"
    assert 0.65 <= xmax <= 0.75, f"xmax {xmax} should be near 0.69"


def test_stage2_judge_auto_detect_comb_roi_fallback(tmp_path):
    """Verifies that Stage 2 falls back to auto_detect_comb_rois when bounding_box is None."""
    img_path = tmp_path / "auto_comb.png"
    img = np.full((600, 800, 3), 255, dtype=np.uint8)
    img[200:202, 250:550] = [50, 50, 50]
    for x in range(250, 551, 45):
        img[180:200, x:x + 2] = [50, 50, 50]
    Image.fromarray(img).save(img_path, format="PNG")

    # Rubric has segmented_comb_box but NO bounding_box
    rubric = RubricSpec(
        rubric_version="1.0",
        document_type="Form",
        extraction_criteria=[
            FieldExtractionCriteria(
                field_name="comb_id",
                field_type="segmented_comb_box",
                bounding_box=None,
                syntactic_rules=SyntacticRule(required=True, type="string"),
                semantic_grounding_rules=SemanticGroundingRule(
                    source_section="ID",
                    verification_criteria="ID",
                    failure_modes=["TEMPLATE_INK_CONFLATION"],
                ),
            )
        ],
    )
    candidate = {"comb_id": "0397H4"}
    mock_client = MagicMock()
    main_resp = {
        "evaluations": [
            {
                "field_name": "comb_id",
                "syntactic_check": "PASS",
                "grounding_check": "PASS",
                "verdict": "PASS",
                "failure_mode": "NONE",
                "justification": "Candidate value",
                "proposed_correction": None,
            }
        ]
    }
    audit_resp = {
        "audit_verdict": "OVERTURNED",
        "conflated_slots": [
            {
                "slot_index": 5,
                "candidate_char": "4",
                "falsification_reason": "Letter C touches baseline tick",
                "corrected_char": "C",
            }
        ],
        "final_verified_text": "0397HC",
        "confidence_score": 0.99,
        "forensic_notes": "Overturned 4 to C",
    }
    mock_client.generate_content_async = AsyncMock(side_effect=[main_resp, audit_resp])

    panel = Stage2JudgePanel(client=mock_client)
    report = asyncio.run(panel.evaluate_single_judge(
        judge_idx=0,
        document_path=str(img_path),
        rubric=rubric,
        candidate_extraction=candidate,
    ))

    assert len(report.evaluations) == 1
    ev = report.evaluations[0]
    assert ev.verdict == CheckResult.FAIL
    assert ev.failure_mode == "TEMPLATE_INK_CONFLATION"
    assert ev.proposed_correction == "0397HC"
    # Verify two calls were made (main eval + comb crop audit)
    assert mock_client.generate_content_async.call_count == 2


def test_stage1_extractor_maintains_zero_thinking(tmp_path):
    """Verifies that Stage 1 primary extractor strictly uses thinking_budget=0."""
    img_path = tmp_path / "zero_thinking.png"
    img = Image.new("RGB", (100, 100), color=(255, 255, 255))
    img.save(img_path, format="PNG")

    rubric = RubricSpec(
        rubric_version="1.0",
        document_type="Form",
        extraction_criteria=[
            FieldExtractionCriteria(
                field_name="name",
                syntactic_rules=SyntacticRule(required=True, type="string"),
                semantic_grounding_rules=SemanticGroundingRule(
                    source_section="SEC1",
                    verification_criteria="Name",
                ),
            )
        ],
    )
    mock_client = MagicMock()
    mock_client.generate_content.return_value = {"name": "Test User"}

    extractor = Stage1Extractor(client=mock_client)
    extractor.extract(document_path=str(img_path), rubric=rubric)

    assert mock_client.generate_content.call_count == 1
    call_kwargs = mock_client.generate_content.call_args.kwargs
    assert call_kwargs.get("thinking_budget") == 0, "Stage 1 must strictly have thinking_budget=0"


def test_stage2_judge_model_and_thinking_configuration():
    """Verifies that Stage 2 judge panel defaults to gemini-3.8-flash and uses thinking_budget=2048."""
    panel = Stage2JudgePanel()
    assert panel.model == "gemini-3.8-flash"
    assert panel.thinking_budget >= 2048


def test_stage1_and_stage2_image_extension_parity():
    """Verifies Stage 1 and Stage 2 accept identical image extensions including .heic/.heif/.gif/.tif."""
    extractor = Stage1Extractor()
    panel = Stage2JudgePanel()
    for ext in (".png", ".jpg", ".jpeg", ".webp", ".tiff", ".tif", ".bmp", ".heic", ".heif", ".gif"):
        sample_path = f"scan{ext}"
        assert extractor._is_image_file(sample_path) is True
        assert panel._is_image_file(sample_path) is True
    assert panel._is_image_file("report.pdf") is False


@pytest.mark.parametrize(
    "bad_bbox",
    [
        (0.6, 0.6, 0.2, 0.2),                 # Inverted
        (0.2, 0.2, 0.2, 0.5),                 # Zero height
        (0.1, 0.5, 0.4, 0.5),                 # Zero width
        (float("nan"), 0.1, 0.5, 0.5),        # NaN
        (0.1, 0.1, float("inf"), 0.5),        # Inf
        (1.2, 0.1, 1.5, 0.5),                 # Out of [0, 1]
        (0.1, 0.2, 0.3),                      # Wrong length
    ],
)
def test_crop_field_roi_and_prepare_payload_reject_malformed_bbox(bad_bbox):
    img = np.full((100, 100, 3), 255, dtype=np.uint8)
    with pytest.raises(ValueError):
        crop_field_roi(img, bad_bbox, padding_px=0)
    with pytest.raises(ValueError):
        prepare_crop_payload(img, bad_bbox)


def test_comb_filter_accepts_2d_grayscale_numpy_arrays():
    gray = np.full((100, 100), 255, dtype=np.uint8)
    # Draw thin vertical tick and curved stroke
    gray[20:45, 50:52] = 40
    gray[40:60, 20:35] = 30

    ticks_cleaned = suppress_vertical_ticks(gray, min_tick_height=7, max_tick_width=2)
    assert ticks_cleaned.shape == (100, 100, 3)

    comb_cleaned = suppress_comb_lines(gray)
    assert comb_cleaned.shape == (100, 100, 3)

    png_bytes = prepare_crop_payload(gray, (0.1, 0.1, 0.9, 0.9))
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")


def test_auto_detect_comb_rois_detects_bottom_edge_row():
    """Comb row extending to the bottom row (r == h - 1) must still be emitted."""
    img = np.full((400, 800, 3), 255, dtype=np.uint8)
    # Comb row touching bottom edge: rows 375..400 (height=25, within [15, 48])
    img[398:400, 200:520] = [40, 40, 40]
    for x in range(200, 521, 40):
        img[375:400, x:x + 2] = [40, 40, 40]

    rois = auto_detect_comb_rois(img, min_width_ratio=0.08)
    assert len(rois) == 1
    ymin, xmin, ymax, xmax = rois[0]
    assert ymax == pytest.approx(1.0)
    assert ymin < ymax


def test_prepare_crop_payload_defaults_to_3_percent_padding():
    """Default prepare_crop_payload uses 3% padding_ratio rather than fixed 15px."""
    img = np.full((200, 100, 3), 255, dtype=np.uint8)
    png_bytes = prepare_crop_payload(img, (0.2, 0.1, 0.4, 0.5))
    with Image.open(io.BytesIO(png_bytes)) as decoded:
        # H=200*0.2 + 2*(200*0.03) = 52; W=100*0.4 + 2*(100*0.03) = 46
        assert decoded.size == (46, 52)


def test_stage2_multi_comb_auto_rois_assigns_distinct_rois_and_tracks_exec_time(tmp_path):
    """Multiple comb fields without explicit bounding_box get distinct auto_rois and exec_time includes audits."""
    img_path = tmp_path / "two_combs.png"
    img = np.full((600, 800, 3), 255, dtype=np.uint8)
    # Two distinct comb rows
    for base_y in (180, 380):
        img[base_y + 20:base_y + 22, 200:560] = [40, 40, 40]
        for x in range(200, 561, 45):
            img[base_y:base_y + 20, x:x + 2] = [40, 40, 40]
    Image.fromarray(img).save(img_path, format="PNG")

    rubric = RubricSpec(
        rubric_version="1.0",
        document_type="MultiCombForm",
        extraction_criteria=[
            FieldExtractionCriteria(
                field_name="comb_1",
                field_type="segmented_comb_box",
                bounding_box=None,
                syntactic_rules=SyntacticRule(),
                semantic_grounding_rules=SemanticGroundingRule(),
            ),
            FieldExtractionCriteria(
                field_name="comb_2",
                field_type="segmented_comb_box",
                bounding_box=None,
                syntactic_rules=SyntacticRule(),
                semantic_grounding_rules=SemanticGroundingRule(),
            ),
            FieldExtractionCriteria(
                field_name="comb_3_no_roi",
                field_type="segmented_comb_box",
                bounding_box=None,
                syntactic_rules=SyntacticRule(),
                semantic_grounding_rules=SemanticGroundingRule(),
            ),
        ],
    )
    candidate = {"comb_1": "AAA", "comb_2": "BBB", "comb_3_no_roi": "CCC"}

    captured_crops = []

    async def fake_generate(**kwargs):
        if kwargs.get("document_b64"):
            await asyncio.sleep(0.05)
            captured_crops.append(kwargs["document_b64"])
            return {"audit_verdict": "CONFIRMED", "final_verified_text": "OK", "forensic_notes": "ok"}
        return {
            "evaluations": [
                {
                    "field_name": fn,
                    "syntactic_check": "PASS",
                    "grounding_check": "PASS",
                    "verdict": "PASS",
                    "failure_mode": "NONE",
                    "justification": "ok",
                }
                for fn in candidate
            ]
        }

    mock_client = MagicMock()
    mock_client.generate_content_async = AsyncMock(side_effect=fake_generate)

    panel = Stage2JudgePanel(client=mock_client)
    report = asyncio.run(
        panel.evaluate_single_judge(
            judge_idx=0,
            document_path=str(img_path),
            rubric=rubric,
            candidate_extraction=candidate,
        )
    )

    # Exactly 2 crops audited (for the 2 detected ROIs); 3rd field does NOT reuse auto_rois[0]
    assert len(captured_crops) == 2
    assert mock_client.generate_content_async.call_count == 3
    # exec_time must include the two 0.05s comb audit awaits
    assert report.execution_time_seconds >= 0.09


def test_comb_audit_fails_closed_when_primary_judge_omits_field():
    """Comb audit must not fabricate PASS for a comb field omitted from primary evaluation."""
    evals_unknown = []
    Stage2JudgePanel._apply_comb_audit_result(
        evaluations=evals_unknown,
        field_name="registration_id",
        cand_val="0397H4",
        audit_raw={"audit_verdict": "UNEXPECTED"},
    )
    assert evals_unknown == []

    evals_empty = []
    Stage2JudgePanel._apply_comb_audit_result(
        evaluations=evals_empty,
        field_name="registration_id",
        cand_val="0397H4",
        audit_raw={},
    )
    assert evals_empty == []

    evals_confirmed = []
    Stage2JudgePanel._apply_comb_audit_result(
        evaluations=evals_confirmed,
        field_name="registration_id",
        cand_val="0397H4",
        audit_raw={"audit_verdict": "CONFIRMED", "forensic_notes": "Ink matches."},
    )
    assert evals_confirmed == []

    evals_overturned = []
    Stage2JudgePanel._apply_comb_audit_result(
        evaluations=evals_overturned,
        field_name="registration_id",
        cand_val="0397H4",
        audit_raw={
            "audit_verdict": "OVERTURNED",
            "final_verified_text": "0397HC",
            "forensic_notes": "Slot 6 is C touching tick.",
        },
    )
    assert len(evals_overturned) == 1
    assert evals_overturned[0].verdict == CheckResult.FAIL
    assert evals_overturned[0].syntactic_check == CheckResult.FAIL
    assert evals_overturned[0].grounding_check == CheckResult.FAIL
    assert evals_overturned[0].failure_mode == "TEMPLATE_INK_CONFLATION"
    assert evals_overturned[0].proposed_correction == "0397HC"


def test_stage1_parse_comb_crop_text_handles_malformed_slots_and_zero():
    assert Stage1Extractor._parse_comb_crop_text({"extracted_text": 0}) == "0"
    assert Stage1Extractor._parse_comb_crop_text({"segmented_slots": "not-a-list"}) == ""
    assert (
        Stage1Extractor._parse_comb_crop_text(
            {"segmented_slots": [None, "bad", {"detected_character": 0}, {"detected_character": "A"}]}
        )
        == "0A"
    )


def test_comb_audit_updates_duplicates_and_preserves_syntactic_failure_mode():
    from pdf_consensus_evaluator.models import JudgeEvaluation

    # Duplicate evaluations must both be updated on CONFIRMED and preserve syntactic FAIL mode
    evals = [
        JudgeEvaluation(
            field_name="reg_id",
            syntactic_check=CheckResult.FAIL,
            grounding_check=CheckResult.FAIL,
            verdict=CheckResult.FAIL,
            failure_mode="TEMPLATE_INK_CONFLATION",
            justification="",
            proposed_correction="0397HC",
        ),
        JudgeEvaluation(
            field_name="reg_id",
            syntactic_check=CheckResult.PASS,
            grounding_check=CheckResult.FAIL,
            verdict=CheckResult.FAIL,
            failure_mode="TEMPLATE_INK_CONFLATION",
            justification="",
            proposed_correction="0397HC",
        ),
    ]
    Stage2JudgePanel._apply_comb_audit_result(
        evaluations=evals,
        field_name="reg_id",
        cand_val="0397H4",
        audit_raw={"audit_verdict": "CONFIRMED", "forensic_notes": "Ink matches candidate."},
    )
    assert evals[0].grounding_check == CheckResult.PASS
    assert evals[0].verdict == CheckResult.FAIL
    assert evals[0].failure_mode == "FORMAT_MISMATCH"
    assert evals[1].verdict == CheckResult.PASS
    assert evals[1].failure_mode == "NONE"


def test_comb_filter_rejects_empty_arrays_and_invalid_params():
    empty = np.zeros((0, 10, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        suppress_vertical_ticks(empty)
    with pytest.raises(ValueError):
        suppress_comb_lines(empty)

    img = np.full((20, 20, 3), 255, dtype=np.uint8)
    with pytest.raises(ValueError):
        suppress_vertical_ticks(img, min_tick_height=0)
    with pytest.raises(ValueError):
        suppress_vertical_ticks(img, max_tick_width=-1)
    with pytest.raises(ValueError):
        crop_field_roi(img, (0.1, 0.1, 0.5, 0.5), padding_px=1.5)  # type: ignore[arg-type]


def test_stage2_and_pipeline_reject_invalid_init_bounds():
    from pdf_consensus_evaluator.pipeline import ExtractionConsensusPipeline

    with pytest.raises(ValueError):
        Stage2JudgePanel(num_judges=0)
    with pytest.raises(ValueError):
        Stage2JudgePanel(thinking_budget=-1)
    with pytest.raises(ValueError):
        Stage2JudgePanel(judge_timeout=float("nan"))
    with pytest.raises(ValueError):
        Stage2JudgePanel(model="bad/model?x=1")
    with pytest.raises(ValueError):
        Stage1Extractor(model="bad/model?x=1")
    with pytest.raises(ValueError):
        ExtractionConsensusPipeline(api_key="test-key", judge_timeout=0)

    pipe = ExtractionConsensusPipeline(api_key="test-key", judge_timeout=12.0)
    assert pipe.client.timeout == 12.0


