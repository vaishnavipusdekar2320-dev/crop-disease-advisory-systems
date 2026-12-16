"""Synthetic biological leaf generator for built-in project demonstration samples."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SampleKey = Literal["healthy", "moderate_blight", "severe_rust"]


def _build_base_leaf(width: int = 560, height: int = 440, seed: int = 42) -> tuple[Image.Image, np.ndarray]:
    """Create a realistic ovate crop leaf with serrated margins, midrib, and veins."""
    rng = np.random.default_rng(seed)

    # Clean off-white laboratory background
    bg_color = (244, 246, 240)
    canvas = Image.new("RGB", (width, height), bg_color)
    mask = Image.new("L", (width, height), 0)
    mask_draw = ImageDraw.Draw(mask)

    cx = width * 0.52
    cy = height * 0.50
    rx = width * 0.34
    ry = height * 0.25

    # Generate serrated ovate leaf polygon
    points: list[tuple[float, float]] = []
    num_pts = 180
    for i in range(num_pts):
        theta = (2.0 * math.pi * i) / num_pts
        # Taper towards leaf tip (right) and rounder base (left)
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        taper = 1.0 - 0.32 * max(0.0, cos_t)
        serration = 1.0 + 0.035 * math.sin(theta * 24.0)
        px = cx + rx * cos_t * serration
        py = cy + ry * sin_t * taper * serration
        points.append((px, py))

    mask_draw.polygon(points, fill=255)
    leaf_mask_arr = np.asarray(mask, dtype=np.uint8) > 127

    # Rich organic chlorophyll base with subtle spatial variation
    yy, xx = np.mgrid[0:height, 0:width]
    grad = ((xx - (cx - rx)) / max(1.0, 2.0 * rx)) * 14.0
    noise = rng.normal(0.0, 4.5, size=(height, width))

    arr = np.asarray(canvas, dtype=np.float32).copy()
    arr[leaf_mask_arr, 0] = np.clip(52.0 + grad[leaf_mask_arr] * 0.4 + noise[leaf_mask_arr], 30, 120)
    arr[leaf_mask_arr, 1] = np.clip(138.0 + grad[leaf_mask_arr] * 0.8 + noise[leaf_mask_arr], 95, 195)
    arr[leaf_mask_arr, 2] = np.clip(48.0 + noise[leaf_mask_arr] * 0.6, 25, 100)

    leaf_img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(leaf_img)

    # Petiole (leaf stem) on the left
    stem_pts = [
        (cx - rx - 46, cy + 6),
        (cx - rx + 10, cy + 2),
        (cx - rx + 10, cy - 5),
        (cx - rx - 46, cy - 2),
    ]
    draw.polygon(stem_pts, fill=(84, 130, 58))

    # Central midrib vein
    draw.line(
        [(cx - rx + 4, cy), (cx + rx - 10, cy)],
        fill=(128, 178, 86),
        width=5,
    )

    # Branching lateral veins
    for frac in (-0.65, -0.40, -0.15, 0.12, 0.38, 0.62):
        vx = cx + rx * frac
        span_y = ry * (1.0 - 0.35 * max(0.0, frac)) * 0.72
        draw.line([(vx, cy), (vx + 36, cy - span_y)], fill=(116, 168, 78), width=2)
        draw.line([(vx, cy), (vx + 36, cy + span_y)], fill=(116, 168, 78), width=2)

    return leaf_img, leaf_mask_arr


def _paint_spot(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    rx: float,
    ry: float,
    halo_color: tuple[int, int, int],
    core_color: tuple[int, int, int],
    ring_color: tuple[int, int, int] | None = None,
) -> None:
    """Draw a multi-layered biological lesion spot with chlorotic halo."""
    draw.ellipse([x - rx * 1.35, y - ry * 1.35, x + rx * 1.35, y + ry * 1.35], fill=halo_color)
    draw.ellipse([x - rx, y - ry, x + rx, y + ry], fill=core_color)
    if ring_color is not None:
        draw.ellipse([x - rx * 0.55, y - ry * 0.55, x + rx * 0.55, y + ry * 0.55], fill=ring_color)


def generate_sample_leaf(sample_key: SampleKey) -> Image.Image:
    """Generate one of three clean, repeatable demo leaf images using Pillow + NumPy."""
    if sample_key == "healthy":
        leaf_img, _ = _build_base_leaf(seed=101)
        return leaf_img.filter(ImageFilter.SMOOTH_MORE)

    if sample_key == "moderate_blight":
        leaf_img, leaf_mask = _build_base_leaf(seed=202)
        overlay = leaf_img.copy()
        draw = ImageDraw.Draw(overlay)

        # Characteristic Early Blight target lesions (yellow halo + brown concentric core)
        lesions = [
            (235, 175, 28, 24),
            (315, 255, 32, 26),
            (360, 185, 24, 20),
            (270, 275, 22, 18),
            (195, 235, 20, 17),
            (395, 240, 21, 18),
        ]
        for lx, ly, rx, ry in lesions:
            _paint_spot(
                draw,
                lx,
                ly,
                rx,
                ry,
                halo_color=(212, 188, 54),
                core_color=(112, 66, 36),
                ring_color=(78, 44, 24),
            )

        # Clip spots strictly inside the leaf silhouette
        leaf_arr = np.asarray(leaf_img, dtype=np.uint8)
        spot_arr = np.asarray(overlay, dtype=np.uint8)
        combined = np.where(leaf_mask[..., None], spot_arr, leaf_arr)
        return Image.fromarray(combined, mode="RGB").filter(ImageFilter.SMOOTH)

    # severe_rust: widespread rust pustules, chlorosis, and necrotic patches (>55% area)
    leaf_img, leaf_mask = _build_base_leaf(seed=303)
    overlay = leaf_img.copy()
    draw = ImageDraw.Draw(overlay)

    # Broad yellowing chlorosis across major portions of the blade
    draw.ellipse([150, 125, 445, 315], fill=(196, 172, 48))

    rng = np.random.default_rng(303)
    for _ in range(38):
        lx = float(rng.uniform(145, 435))
        ly = float(rng.uniform(135, 305))
        rx = float(rng.uniform(14, 30))
        ry = float(rng.uniform(12, 24))
        _paint_spot(
            draw,
            lx,
            ly,
            rx,
            ry,
            halo_color=(208, 146, 38),
            core_color=(148, 62, 26),
            ring_color=(92, 38, 18),
        )

    leaf_arr = np.asarray(leaf_img, dtype=np.uint8)
    spot_arr = np.asarray(overlay, dtype=np.uint8)
    combined = np.where(leaf_mask[..., None], spot_arr, leaf_arr)
    return Image.fromarray(combined, mode="RGB").filter(ImageFilter.SMOOTH)


SAMPLE_OPTIONS: dict[str, dict[str, str]] = {
    "healthy": {
        "label": "Healthy Crop Leaf",
        "caption": "Clean foliage (expected 0-5% severity)",
    },
    "moderate_blight": {
        "label": "Early Blight Leaf",
        "caption": "Concentric brown lesions with yellow halos (expected Moderate 20-50%)",
    },
    "severe_rust": {
        "label": "Severe Leaf Rust",
        "caption": "Widespread chlorosis & rust pustules (expected Severe >50%)",
    },
}
