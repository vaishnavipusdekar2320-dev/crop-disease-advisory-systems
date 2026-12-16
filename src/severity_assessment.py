"""Data Science Severity Assessment module using Pillow + NumPy (OpenCV-free)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

MAX_ANALYSIS_SIDE = 512


@dataclass
class SeverityMetrics:
    """Quantitative leaf health and lesion severity assessment results."""

    total_image_pixels: int
    total_leaf_pixels: int
    healthy_pixels: int
    infected_pixels: int
    healthy_pct: float
    infected_pct: float
    severity_level: str
    severity_color: str
    overlay_image: Image.Image


def rgb_to_hsv_numpy(rgb_array: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert an uint8 RGB array (H, W, 3) to HSV arrays in pure vectorized NumPy.

    Returns:
      h: Hue in [0, 360) degrees
      s: Saturation in [0, 1]
      v: Value (brightness) in [0, 1]
    """
    arr = rgb_array.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]

    c_max = np.max(arr, axis=-1)
    c_min = np.min(arr, axis=-1)
    delta = c_max - c_min

    h = np.zeros_like(c_max)
    nonzero = delta > 1e-6

    r_max = nonzero & (c_max == r)
    g_max = nonzero & (c_max == g)
    b_max = nonzero & (c_max == b)

    h[r_max] = 60.0 * (((g[r_max] - b[r_max]) / delta[r_max]) % 6.0)
    h[g_max] = 60.0 * (((b[g_max] - r[g_max]) / delta[g_max]) + 2.0)
    h[b_max] = 60.0 * (((r[b_max] - g[b_max]) / delta[b_max]) + 4.0)

    s = np.where(c_max > 1e-6, delta / np.maximum(c_max, 1e-6), 0.0)
    v = c_max
    return h, s, v


def classify_severity(infected_pct: float) -> tuple[str, str]:
    """Map infected leaf area percentage to severity category and display hex color."""
    if infected_pct <= 5.0:
        return "Healthy", "#2E7D32"
    if infected_pct <= 20.0:
        return "Mild", "#D9A404"
    if infected_pct <= 50.0:
        return "Moderate", "#E65100"
    return "Severe", "#C62828"


def _compute_interior_envelope(seed_mask: np.ndarray) -> np.ndarray:
    """Fill enclosed interior regions of a 2D boolean mask using 4-way scanline projection."""
    from_left = np.maximum.accumulate(seed_mask, axis=1)
    from_right = np.maximum.accumulate(seed_mask[:, ::-1], axis=1)[:, ::-1]
    from_top = np.maximum.accumulate(seed_mask, axis=0)
    from_bottom = np.maximum.accumulate(seed_mask[::-1, :], axis=0)[::-1, :]
    return (from_left & from_right) & (from_top & from_bottom)


def _compute_mask_boundary(mask: np.ndarray) -> np.ndarray:
    """Compute a 1-pixel outer contour around a boolean mask using NumPy shifts."""
    padded = np.pad(mask, pad_width=1, mode="constant", constant_values=False)
    neighbors_all = (
        padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return mask & (~neighbors_all)


def assess_leaf_severity(image: Image.Image) -> SeverityMetrics:
    """Segment healthy vs. infected/discolored leaf tissue via HSV color thresholds.

    Steps:
      1. Resize image smoothly (max side 512px) for fast deterministic processing.
      2. Convert RGB -> HSV in pure NumPy.
      3. Separate chlorophyll-healthy green pixels from chlorotic/necrotic/rust pixels.
      4. Include enclosed dark necrotic spots inside the leaf silhouette.
      5. Compute Infected Area (%) and generate a visual lesion-mask overlay image.
    """
    rgb_img = image.convert("RGB")
    width, height = rgb_img.size
    max_dim = max(width, height)
    if max_dim > MAX_ANALYSIS_SIDE:
        scale = MAX_ANALYSIS_SIDE / float(max_dim)
        rgb_img = rgb_img.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.BILINEAR,
        )

    rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
    h, s, v = rgb_to_hsv_numpy(rgb_arr)

    # Healthy chlorophyll tissue: mid-to-deep green hues with meaningful saturation
    healthy_mask = (h >= 66.0) & (h <= 165.0) & (s >= 0.16) & (v >= 0.12)

    # Discolored / symptomatic tissue: yellow chlorosis, orange rust, brown blight, reddish spots
    chromatic_lesion_mask = (
        (((h >= 0.0) & (h < 66.0)) | (h >= 338.0))
        & (s >= 0.15)
        & (v >= 0.09)
    )

    # Combine initial plant tissue candidates to locate the leaf interior
    plant_seed = healthy_mask | chromatic_lesion_mask
    interior_mask = _compute_interior_envelope(plant_seed)

    # Capture dark necrotic lesions or grayish fungal patches strictly enclosed inside the leaf
    dark_necrotic_mask = interior_mask & (v >= 0.04) & (v < 0.26) & (s >= 0.06)
    pale_mildew_mask = interior_mask & (v >= 0.62) & (v <= 0.88) & (s >= 0.08) & (s < 0.16)

    infected_mask = chromatic_lesion_mask | dark_necrotic_mask | pale_mildew_mask
    # Ensure strict mutual exclusivity (healthy wins only if not flagged; chromatic lesions never overlap healthy_mask)
    healthy_mask = healthy_mask & (~infected_mask)
    leaf_mask = healthy_mask | infected_mask

    total_image_pixels = int(rgb_arr.shape[0] * rgb_arr.shape[1])
    healthy_pixels = int(np.count_nonzero(healthy_mask))
    infected_pixels = int(np.count_nonzero(infected_mask))
    total_leaf_pixels = healthy_pixels + infected_pixels

    if total_leaf_pixels > 0:
        infected_pct = round((infected_pixels / total_leaf_pixels) * 100.0, 2)
        healthy_pct = round(100.0 - infected_pct, 2)
    else:
        infected_pct = 0.0
        healthy_pct = 0.0

    severity_level, severity_color = classify_severity(infected_pct)

    # Build a clear, presentation-ready visual lesion-mask overlay
    base_float = rgb_arr.astype(np.float32)
    overlay = np.zeros_like(base_float)

    # Dim non-leaf background softly so the segmented leaf stands out
    bg_mask = ~leaf_mask
    gray_bg = np.mean(base_float, axis=-1, keepdims=True) * 0.45 + 120.0
    overlay[bg_mask] = np.repeat(gray_bg, 3, axis=-1)[bg_mask] * 0.85

    # Keep healthy leaf tissue natural with a subtle emerald clarity boost
    healthy_tint = np.array([46.0, 139.0, 87.0], dtype=np.float32)
    overlay[healthy_mask] = base_float[healthy_mask] * 0.78 + healthy_tint * 0.22

    # Highlight infected/lesion tissue in vivid crimson-coral
    lesion_tint = np.array([225.0, 42.0, 52.0], dtype=np.float32)
    overlay[infected_mask] = base_float[infected_mask] * 0.30 + lesion_tint * 0.70

    # Add crisp amber-red contour around lesion regions
    lesion_border = _compute_mask_boundary(infected_mask)
    overlay[lesion_border] = np.array([255.0, 210.0, 48.0], dtype=np.float32)

    overlay_uint8 = np.clip(overlay, 0, 255).astype(np.uint8)
    overlay_image = Image.fromarray(overlay_uint8, mode="RGB")

    return SeverityMetrics(
        total_image_pixels=total_image_pixels,
        total_leaf_pixels=total_leaf_pixels,
        healthy_pixels=healthy_pixels,
        infected_pixels=infected_pixels,
        healthy_pct=healthy_pct,
        infected_pct=infected_pct,
        severity_level=severity_level,
        severity_color=severity_color,
        overlay_image=overlay_image,
    )
