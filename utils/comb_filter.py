"""Backward-compatible re-export shim for pdf_consensus_evaluator.comb_filter."""

from pdf_consensus_evaluator.comb_filter import (
    DEFAULT_PADDING_RATIO,
    HAS_CV2,
    IMAGE_EXTENSIONS,
    auto_detect_comb_rois,
    crop_field_roi,
    load_image,
    prepare_crop_payload,
    suppress_comb_lines,
    suppress_vertical_ticks,
)

__all__ = [
    "DEFAULT_PADDING_RATIO",
    "HAS_CV2",
    "IMAGE_EXTENSIONS",
    "auto_detect_comb_rois",
    "crop_field_roi",
    "load_image",
    "prepare_crop_payload",
    "suppress_comb_lines",
    "suppress_vertical_ticks",
]
