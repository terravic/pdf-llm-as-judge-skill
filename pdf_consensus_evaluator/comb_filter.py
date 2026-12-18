"""pdf_consensus_evaluator/comb_filter.py

ROI cropping and comb-line artifact suppression for segmented form fields.
Provides dual-engine execution using OpenCV if available, with native
Pillow + NumPy fallback for environments without OpenCV installed.
"""

from __future__ import annotations

import io
import math
import os
from typing import List, Optional, Tuple, Union

import numpy as np

try:
    import cv2

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

from PIL import Image

IMAGE_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".tiff",
    ".tif",
    ".bmp",
    ".webp",
    ".heic",
    ".heif",
    ".gif",
)

DEFAULT_PADDING_RATIO = 0.03

_DARK_PIXEL_THRESHOLD = 180
_TICK_DARK_THRESHOLD = 210
_MIN_COMB_ROW_HEIGHT = 15
_MAX_COMB_ROW_RATIO = 0.12
_ACTIVE_COL_DENSITY = 0.02
_ROW_ENTRY_DENSITY = 0.01
_ROW_EXIT_DENSITY = 0.005


def is_image_file(file_path: Union[str, os.PathLike]) -> bool:
    """Returns True if file_path has a supported raster image extension."""
    return os.path.splitext(os.fspath(file_path))[1].lower() in IMAGE_EXTENSIONS


def _pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    """Converts a PIL Image to a contiguous 3-channel BGR NumPy array."""
    rgb = np.array(pil_img.convert("RGB"))
    return rgb[:, :, ::-1].copy()


def _ensure_bgr(arr: np.ndarray, *, copy: bool = True) -> np.ndarray:
    """Normalizes 2D grayscale, single-channel, or 4-channel arrays into 3-channel BGR."""
    if arr.ndim == 2:
        return np.stack([arr, arr, arr], axis=-1)
    if arr.ndim == 3:
        channels = arr.shape[2]
        if channels == 3:
            return arr.copy() if copy else arr
        if channels == 1:
            return np.repeat(arr, 3, axis=2)
        if channels == 4:
            sliced = arr[:, :, :3]
            return sliced.copy() if copy else sliced
    raise ValueError(f"Unsupported image array shape: {arr.shape}")


def _validate_bbox_norm(bbox_norm: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
    """Validates normalized bounding box (ymin, xmin, ymax, xmax)."""
    if not isinstance(bbox_norm, (tuple, list)) or len(bbox_norm) != 4:
        raise ValueError(f"bounding_box must be a 4-element sequence, got: {bbox_norm!r}")

    coords: List[float] = []
    for val in bbox_norm:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(f"bounding_box coordinates must be numeric, got: {bbox_norm!r}")
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"bounding_box coordinates must be finite, got: {bbox_norm!r}")
        coords.append(fval)

    ymin, xmin, ymax, xmax = coords
    if ymin >= ymax or xmin >= xmax:
        raise ValueError(
            f"Invalid normalized bounding_box (expected ymin < ymax and xmin < xmax): {bbox_norm!r}"
        )
    if ymax <= 0.0 or xmax <= 0.0 or ymin >= 1.0 or xmin >= 1.0:
        raise ValueError(
            f"Normalized bounding_box falls completely outside [0.0, 1.0]: {bbox_norm!r}"
        )
    return (ymin, xmin, ymax, xmax)


def _load_bgr(
    source: Union[str, os.PathLike, bytes, np.ndarray, Image.Image],
    *,
    copy: bool = True,
) -> np.ndarray:
    """Internal image loader supporting zero-copy ndarray views for read-only callers."""
    if isinstance(source, np.ndarray):
        return _ensure_bgr(source, copy=copy)
    if isinstance(source, bytes):
        if HAS_CV2:
            nparr = np.frombuffer(source, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is not None:
                return img
        with Image.open(io.BytesIO(source)) as pil_img:
            return _pil_to_bgr(pil_img)
    if isinstance(source, (str, os.PathLike)):
        path_str = os.fspath(source)
        if HAS_CV2:
            img = cv2.imread(path_str)
            if img is not None:
                return img
        with Image.open(path_str) as pil_img:
            return _pil_to_bgr(pil_img)
    if isinstance(source, Image.Image):
        return _pil_to_bgr(source)
    raise TypeError(f"Unsupported image source type: {type(source)}")


def load_image(source: Union[str, os.PathLike, bytes, np.ndarray, Image.Image]) -> np.ndarray:
    """Loads an image from a file path, byte buffer, PIL Image, or NumPy array into BGR format."""
    return _load_bgr(source, copy=True)


def _binary_open_vertical(mask: np.ndarray, min_run: int) -> np.ndarray:
    """1D vertical binary morphological opening in pure NumPy (mirrors OpenCV MORPH_OPEN)."""
    if min_run <= 1:
        return mask.copy()
    h, w = mask.shape
    if min_run > h:
        return np.zeros((h, w), dtype=bool)
    prefix = np.empty((h + 1, w), dtype=np.int32)
    prefix[0] = 0
    np.cumsum(mask, axis=0, out=prefix[1:])
    full_windows = (prefix[min_run:] - prefix[:-min_run]) == min_run
    diff = np.zeros((h + 1, w), dtype=np.int32)
    diff[: h - min_run + 1] += full_windows
    diff[min_run:] -= full_windows
    return np.cumsum(diff[:-1], axis=0) > 0


def crop_field_roi(
    image: Union[np.ndarray, Image.Image, str, os.PathLike, bytes],
    bbox_norm: Tuple[float, float, float, float],
    padding_px: int = 15,
    padding_ratio: Optional[float] = None,
) -> np.ndarray:
    """Extracts a high-resolution sub-image from a full-page image using normalized coordinates.

    Args:
        image: Full-page image as BGR NumPy array, PIL Image, file path, or bytes.
        bbox_norm: Tuple of (ymin, xmin, ymax, xmax) normalized to [0.0, 1.0].
        padding_px: Pixel buffer added around boundary to preserve outer strokes.
        padding_ratio: Optional fractional buffer (e.g. 0.03 for 3%). Overrides padding_px if set.

    Returns:
        High-resolution cropped BGR NumPy array.
    """
    ymin, xmin, ymax, xmax = _validate_bbox_norm(bbox_norm)
    img_bgr = _load_bgr(image, copy=False)
    h, w = img_bgr.shape[:2]
    if h == 0 or w == 0:
        raise ValueError(f"Cannot crop empty image with shape {img_bgr.shape}")

    if padding_ratio is not None:
        if isinstance(padding_ratio, bool) or not math.isfinite(padding_ratio) or padding_ratio < 0.0:
            raise ValueError(f"padding_ratio must be a non-negative finite float, got {padding_ratio!r}")
        pad_y = int(h * padding_ratio)
        pad_x = int(w * padding_ratio)
    else:
        if isinstance(padding_px, bool) or not isinstance(padding_px, int) or padding_px < 0:
            raise ValueError(f"padding_px must be a non-negative integer, got {padding_px!r}")
        pad_y = pad_x = padding_px

    y1 = max(0, int(ymin * h) - pad_y)
    x1 = max(0, int(xmin * w) - pad_x)
    y2 = min(h, int(ymax * h) + pad_y)
    x2 = min(w, int(xmax * w) + pad_x)

    if y2 <= y1 or x2 <= x1:
        raise ValueError(
            f"Cropped ROI is empty for bounding_box={bbox_norm!r} on image shape {(h, w)}"
        )

    return img_bgr[y1:y2, x1:x2].copy()


def suppress_vertical_ticks(
    img_bgr: np.ndarray,
    min_tick_height: int = 7,
    max_tick_width: int = 2,
) -> np.ndarray:
    """Suppresses thin vertical tick marks and dividers using morphological structure filtering.

    Operates on both black ink and gray/black template lines. Differentiates thin vertical
    linear segments (comb ticks and cell dividers) from curved and thick pen strokes.
    """
    if isinstance(min_tick_height, bool) or not isinstance(min_tick_height, int) or min_tick_height < 1:
        raise ValueError(f"min_tick_height must be an int >= 1, got {min_tick_height!r}")
    if isinstance(max_tick_width, bool) or not isinstance(max_tick_width, int) or max_tick_width < 0:
        raise ValueError(f"max_tick_width must be an int >= 0, got {max_tick_width!r}")

    normalized = _ensure_bgr(img_bgr, copy=False)
    if normalized.shape[0] == 0 or normalized.shape[1] == 0:
        raise ValueError(f"Cannot filter empty image with shape {normalized.shape}")

    if HAS_CV2:
        gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, _TICK_DARK_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
        kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_tick_height))
        kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (max_tick_width + 1, 1))
        v_open = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_v)
        h_open = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_h)
        pure_ticks = cv2.bitwise_and(v_open, cv2.bitwise_not(h_open))
        cleaned = normalized.copy()
        cleaned[pure_ticks > 0] = [255, 255, 255]
        return cleaned

    # Pure-NumPy fallback mirrors OpenCV MORPH_OPEN without float64 mean upcasting
    is_dark = normalized.sum(axis=2, dtype=np.uint16) < (_TICK_DARK_THRESHOLD * 3)
    v_open = _binary_open_vertical(is_dark, min_tick_height)
    h_open = _binary_open_vertical(is_dark.T, max_tick_width + 1).T
    tick_mask = v_open & ~h_open
    cleaned = normalized.copy()
    cleaned[tick_mask] = 255
    return cleaned


def suppress_comb_lines(
    crop_bgr: Union[np.ndarray, Image.Image],
    saturation_threshold: int = 28,
    value_threshold: int = 225,
    min_tick_height: int = 7,
    max_tick_width: int = 2,
) -> np.ndarray:
    """Suppresses pre-printed black/gray form tick marks while isolating pen ink.

    Handles both colored pen ink (e.g., blue/purple) and black ballpoint ink.
    """
    img_bgr = _load_bgr(crop_bgr, copy=False)
    if img_bgr.shape[0] == 0 or img_bgr.shape[1] == 0:
        raise ValueError(f"Cannot filter empty image with shape {img_bgr.shape}")

    if HAS_CV2:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        _, s, v = cv2.split(hsv)
    else:
        rgb = img_bgr[:, :, ::-1]
        pil_rgb = Image.fromarray(rgb)
        hsv_arr = np.array(pil_rgb.convert("HSV"))
        s = hsv_arr[:, :, 1]
        v = hsv_arr[:, :, 2]

    colored_ink_mask = (s > saturation_threshold) & (v < value_threshold)

    target = img_bgr
    if np.sum(colored_ink_mask) >= 30:
        target = np.full_like(img_bgr, 255)
        target[colored_ink_mask] = img_bgr[colored_ink_mask]

    return suppress_vertical_ticks(
        target,
        min_tick_height=min_tick_height,
        max_tick_width=max_tick_width,
    )


def auto_detect_comb_rois(
    image: Union[np.ndarray, Image.Image, str, os.PathLike, bytes],
    min_width_ratio: float = 0.08,
) -> List[Tuple[float, float, float, float]]:
    """Automatically locates candidate segmented comb box or grid ROIs on a form image."""
    img_bgr = _load_bgr(image, copy=False)
    h, w = img_bgr.shape[:2]
    if h == 0 or w == 0:
        return []

    is_dark = img_bgr.sum(axis=2, dtype=np.uint16) < (_DARK_PIXEL_THRESHOLD * 3)

    rois: List[Tuple[float, float, float, float]] = []
    row_density = np.mean(is_dark, axis=1)

    def _emit_if_candidate(start_r: int, end_r: int) -> None:
        row_h = end_r - start_r
        if not (_MIN_COMB_ROW_HEIGHT <= row_h <= int(h * _MAX_COMB_ROW_RATIO)):
            return
        sub = is_dark[start_r:end_r, :]
        col_proj = np.mean(sub, axis=0)
        active_cols = np.where(col_proj > _ACTIVE_COL_DENSITY)[0]
        if len(active_cols) == 0:
            return
        c_start, c_end = active_cols[0], active_cols[-1]
        if (c_end - c_start + 1) / w >= min_width_ratio:
            ymin = max(0.0, float(start_r) / h)
            xmin = max(0.0, float(c_start) / w)
            ymax = min(1.0, float(end_r) / h)
            xmax = min(1.0, float(c_end + 1) / w)
            rois.append((ymin, xmin, ymax, xmax))

    in_row = False
    start_r = 0
    for r in range(h):
        if row_density[r] > _ROW_ENTRY_DENSITY and not in_row:
            in_row = True
            start_r = r
        elif row_density[r] <= _ROW_EXIT_DENSITY and in_row:
            in_row = False
            _emit_if_candidate(start_r, r)

    # Flush a comb row that extends all the way to the bottom image edge
    if in_row:
        _emit_if_candidate(start_r, h)

    return rois


def prepare_crop_payload(
    full_image_bgr: Union[np.ndarray, Image.Image, str, os.PathLike, bytes],
    bbox_norm: Tuple[float, float, float, float],
    padding_px: Optional[int] = None,
    padding_ratio: Optional[float] = None,
) -> bytes:
    """Crops, filters, and encodes the field to PNG bytes for LLM payload.

    Defaults to 3% contextual padding (padding_ratio=0.03) unless padding_px or
    padding_ratio is explicitly specified.
    """
    resolved_ratio = DEFAULT_PADDING_RATIO if (padding_ratio is None and padding_px is None) else padding_ratio
    raw_crop = crop_field_roi(
        full_image_bgr,
        bbox_norm,
        padding_px=0 if padding_px is None else padding_px,
        padding_ratio=resolved_ratio,
    )

    filtered_crop = suppress_comb_lines(raw_crop)

    if HAS_CV2:
        success, buffer = cv2.imencode(
            ".png", filtered_crop, [cv2.IMWRITE_PNG_COMPRESSION, 3]
        )
        if not success:
            raise ValueError("Failed to encode cropped image to PNG buffer.")
        return buffer.tobytes()

    rgb = filtered_crop[:, :, ::-1]
    pil_img = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", compress_level=3)
    return buf.getvalue()
