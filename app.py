"""AI-Based Crop Disease Detection, Severity Assessment & Smart Advisory System.

Complete, cloud-ready single-file Streamlit application for BSc Data Science & AI:
  1. Silent GEMINI_API_KEY configuration (st.secrets -> os.environ)
  2. Gemini 3.8 Flash primary + Gemini 3.5 Flash Lite fallback (JPEG bytes, JSON output)
  3. AI-first strict crop/leaf validation (halts immediately on non-plant photos)
  4. OpenCV-free Pillow + NumPy HSV segmentation (<=512x512, neutral background filtered)
  5. Farmer tools: Upload / Live Camera / 3 Demo Leaf Samples (Healthy, Mild, Severe),
     Root Cause, Yield Impact, Urgency, Smart Spray Tank Calculator, Multilingual Advisory,
     AI Agronomist Q&A, Field History Analytics (CSV), & PDF Report (fpdf2 + tempfile)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import hashlib
import html
import io
import json
import math
import os
import re
import tempfile
from typing import Any, Literal
import unicodedata

from fpdf import FPDF
from google import genai
from google.genai import types
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageOps, UnidentifiedImageError
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
PRIMARY_MODEL = "gemini-3.8-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"
MAX_API_IMAGE_SIZE = (1024, 1024)
MAX_CV_IMAGE_SIZE = (512, 512)

GROWTH_STAGES = ["Seedling", "Vegetative", "Flowering", "Fruiting"]
WEATHER_CONDITIONS = ["Dry & Sunny", "Warm & Humid", "Heavy Rain/Wet", "Cool & Damp"]
OUTPUT_LANGUAGES = ["English", "Hindi", "Marathi"]

WATER_LITERS_PER_ACRE: dict[str, float] = {
    "Seedling": 120.0,
    "Vegetative": 150.0,
    "Flowering": 180.0,
    "Fruiting": 200.0,
}

SampleKey = Literal["healthy", "mild_blight", "severe_rust"]

SAMPLE_OPTIONS: dict[str, dict[str, str]] = {
    "healthy": {
        "label": "Healthy Leaf Sample",
        "caption": "Clean chlorophyll foliage (0-5% Healthy)",
    },
    "mild_blight": {
        "label": "Mild Early Blight Sample",
        "caption": "Localized target lesions with yellow halos (5-20% Mild)",
    },
    "severe_rust": {
        "label": "Severe Leaf Rust Sample",
        "caption": "Widespread chlorosis & rust pustules (>50% Severe)",
    },
}

_UNICODE_REPLACEMENTS = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "--",
    "\u2022": "*",
    "\u2026": "...",
    "\u00b0": " deg",
    "\u2264": "<=",
    "\u2265": ">=",
    "\u2192": "->",
    "\u00d7": "x",
    "\u00a0": " ",
}

st.set_page_config(
    page_title="CropCare AI | Crop Disease Detection & Smart Advisory",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------
@dataclass
class SeverityAnalysis:
    """Quantitative 3-stage HSV segmentation outputs and visual masks."""

    total_image_pixels: int
    total_leaf_pixels: int
    healthy_pixels: int
    chlorosis_pixels: int
    necrosis_pixels: int
    infected_pixels: int
    healthy_pct: float
    chlorosis_pct: float
    necrosis_pct: float
    infected_pct: float
    severity_level: str
    severity_color: str
    original_resized: Image.Image
    binary_mask_image: Image.Image
    heatmap_overlay_image: Image.Image


@dataclass
class SpreadRiskResult:
    """Context-aware disease spread risk assessment."""

    risk_level: str
    risk_score: int
    risk_color: str
    rationale: str


# ---------------------------------------------------------------------------
# Stage 1: Silent API Key Lookup & Gemini 3.8 / 3.5 Vision Integration
# ---------------------------------------------------------------------------
def get_silent_api_key() -> str:
    """Silently read GEMINI_API_KEY from st.secrets first, then os.environ."""
    raw_key = ""
    try:
        raw_key = str(st.secrets.get("GEMINI_API_KEY", "") or "")
    except Exception:  # noqa: BLE001 - st.secrets raises if no secrets file exists
        raw_key = ""

    cleaned = raw_key.strip().strip('"').strip("'").strip()
    if cleaned and cleaned != "your-google-gemini-api-key-here":
        return cleaned

    try:
        env_raw = str(os.environ.get("GEMINI_API_KEY", "") or "")
        env_cleaned = env_raw.strip().strip('"').strip("'").strip()
        if env_cleaned and env_cleaned != "your-google-gemini-api-key-here":
            return env_cleaned
    except Exception:  # noqa: BLE001
        pass

    return ""


def _encode_image_to_jpeg_part(image: Image.Image) -> types.Part:
    """Convert to RGB, resize if >1024x1024, and encode as JPEG bytes Part."""
    normalized = ImageOps.exif_transpose(image).convert("RGB")
    normalized.thumbnail(MAX_API_IMAGE_SIZE, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    normalized.save(buf, format="JPEG", quality=90)
    return types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")


def _strip_json_fences(text: str) -> str:
    """Strip markdown code fences if present before JSON parsing."""
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _safe_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes"}
    return default


def _safe_int(val: Any, default: int = 0, low: int = 0, high: int = 100) -> int:
    try:
        parsed = int(round(float(val)))
        return max(low, min(high, parsed))
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float = 0.0, low: float = 0.0, high: float = 100.0) -> float:
    try:
        parsed = float(val)
        return max(low, min(high, parsed))
    except (TypeError, ValueError):
        return default


def _safe_str(val: Any, default: str = "") -> str:
    if val is None:
        return default
    txt = str(val).strip()
    return txt if txt else default


def _safe_str_list(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(item).strip() for item in val if str(item).strip()]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return []


def _normalize_diagnosis_dict(raw: Any) -> dict[str, Any]:
    """Normalize JSON response via .get() with safe defaults so KeyError is impossible."""
    d = raw if isinstance(raw, dict) else {}

    valid_pathogens = {"Fungal", "Bacterial", "Viral", "Pest", "Nutrient Deficiency", "None"}
    pathogen = _safe_str(d.get("pathogen_type"), "None")
    if pathogen not in valid_pathogens:
        pathogen = "None"

    valid_conf = {"High", "Medium", "Low"}
    conf_label = _safe_str(d.get("confidence_label"), "Medium")
    if conf_label not in valid_conf:
        conf_label = "Medium"

    valid_urgencies = {"Act within 24-48 hours", "Act within 3-5 days", "Routine Monitoring"}
    urgency = _safe_str(d.get("action_urgency"), "Routine Monitoring")
    if urgency not in valid_urgencies:
        urgency = "Routine Monitoring"

    unit = _safe_str(d.get("dosage_unit"), "ml").lower()
    if unit not in {"ml", "g"}:
        unit = "ml"

    raw_fallback = d.get("english_advisory_for_pdf")
    fb = raw_fallback if isinstance(raw_fallback, dict) else {}

    return {
        "is_crop_or_leaf": _safe_bool(d.get("is_crop_or_leaf"), False),
        "crop_name": _safe_str(d.get("crop_name"), "Unknown Crop"),
        "disease_name": _safe_str(d.get("disease_name"), "Unknown"),
        "pathogen_type": pathogen,
        "confidence_score": _safe_int(d.get("confidence_score"), 0, 0, 100),
        "confidence_label": conf_label,
        "yield_loss_risk_pct": _safe_int(d.get("yield_loss_risk_pct"), 0, 0, 100),
        "action_urgency": urgency,
        "root_cause_explanation": _safe_str(
            d.get("root_cause_explanation"),
            "Triggered by environmental moisture, temperature stress, or local pathogen presence.",
        ),
        "visual_symptoms": _safe_str_list(d.get("visual_symptoms")),
        "immediate_actions": _safe_str_list(d.get("immediate_actions")),
        "organic_remedies": _safe_str_list(d.get("organic_remedies")),
        "recommended_medicine_name": _safe_str(d.get("recommended_medicine_name"), "No chemical spray required"),
        "dosage_per_liter": _safe_float(d.get("dosage_per_liter"), 0.0, 0.0, 50.0),
        "dosage_unit": unit,
        "pre_harvest_interval_days": _safe_int(d.get("pre_harvest_interval_days"), 0, 0, 60),
        "chemical_treatments": _safe_str_list(d.get("chemical_treatments")),
        "chemical_safety_warning": _safe_str(
            d.get("chemical_safety_warning"),
            "Wear gloves and a mask while spraying, follow label instructions, and observe harvest waiting periods.",
        ),
        "prevention_tips": _safe_str_list(d.get("prevention_tips")),
        "english_advisory_for_pdf": {
            "root_cause_explanation": _safe_str(fb.get("root_cause_explanation")),
            "recommended_medicine_name": _safe_str(fb.get("recommended_medicine_name")),
            "immediate_actions": _safe_str_list(fb.get("immediate_actions")),
            "organic_remedies": _safe_str_list(fb.get("organic_remedies")),
            "chemical_treatments": _safe_str_list(fb.get("chemical_treatments")),
            "chemical_safety_warning": _safe_str(fb.get("chemical_safety_warning")),
            "prevention_tips": _safe_str_list(fb.get("prevention_tips")),
        },
    }


def _build_gemini_prompt(growth_stage: str, weather: str, output_language: str) -> str:
    """Build strict JSON instruction prompt for crop validation and farmer advisory."""
    bilingual_rule = (
        "Since Output Language is English, leave english_advisory_for_pdf fields empty."
        if output_language == "English"
        else (
            f"Write root_cause_explanation, visual_symptoms, immediate_actions, organic_remedies, "
            f"chemical_treatments, chemical_safety_warning, and prevention_tips in simple, natural "
            f"{output_language} (Devanagari script). Also populate english_advisory_for_pdf with concise "
            f"English translations of those exact fields for PDF export."
        )
    )
    return (
        "You are an expert agricultural plant pathologist and farmer extension advisor.\n"
        "Return ONLY a valid JSON object matching this exact structure (no markdown, no extra text):\n"
        "{\n"
        '  "is_crop_or_leaf": true or false,\n'
        '  "crop_name": "Tomato",\n'
        '  "disease_name": "Early Blight" or "Healthy",\n'
        '  "pathogen_type": "Fungal" | "Bacterial" | "Viral" | "Pest" | "Nutrient Deficiency" | "None",\n'
        '  "confidence_score": 0 to 100,\n'
        '  "confidence_label": "High" | "Medium" | "Low",\n'
        '  "yield_loss_risk_pct": 0 to 100,\n'
        '  "action_urgency": "Act within 24-48 hours" | "Act within 3-5 days" | "Routine Monitoring",\n'
        '  "root_cause_explanation": "2-3 simple sentences explaining why this occurred",\n'
        '  "visual_symptoms": ["symptom 1", "symptom 2"],\n'
        '  "immediate_actions": ["step 1", "step 2", "step 3"],\n'
        '  "organic_remedies": ["remedy 1", "remedy 2", "remedy 3"],\n'
        '  "recommended_medicine_name": "Generic active ingredient or No chemical spray required",\n'
        '  "dosage_per_liter": 2.0,\n'
        '  "dosage_unit": "ml" or "g",\n'
        '  "pre_harvest_interval_days": 7,\n'
        '  "chemical_treatments": ["treatment note with dosage per liter"],\n'
        '  "chemical_safety_warning": "PPE & harvest safety reminder",\n'
        '  "prevention_tips": ["tip 1", "tip 2", "tip 3"],\n'
        '  "english_advisory_for_pdf": {\n'
        '    "root_cause_explanation": "",\n'
        '    "recommended_medicine_name": "",\n'
        '    "immediate_actions": [],\n'
        '    "organic_remedies": [],\n'
        '    "chemical_treatments": [],\n'
        '    "chemical_safety_warning": "",\n'
        '    "prevention_tips": []\n'
        "  }\n"
        "}\n\n"
        "RULES:\n"
        "1. Set is_crop_or_leaf=true ONLY if the photo clearly depicts a crop, plant, leaf, stem, fruit, "
        "or botanical leaf sample. If it shows people, walls, furniture, vehicles, animals, text, or non-plant "
        "items, set is_crop_or_leaf=false.\n"
        f"2. Field Context: Crop Growth Stage = {growth_stage}; Recent Weather = {weather}.\n"
        "3. If Healthy or Viral with no chemical cure, set dosage_per_liter=0.0 and "
        "recommended_medicine_name='No chemical spray required'.\n"
        f"4. {bilingual_rule}\n"
        "5. Do not include emojis anywhere."
    )


def _generate_with_model_fallback(
    client: genai.Client,
    contents: Any,
    config: types.GenerateContentConfig | None = None,
) -> Any:
    """Call gemini-3.8-flash first, retrying once with gemini-3.5-flash-lite on error."""
    try:
        if config is not None:
            return client.models.generate_content(model=PRIMARY_MODEL, contents=contents, config=config)
        return client.models.generate_content(model=PRIMARY_MODEL, contents=contents)
    except Exception:  # noqa: BLE001 - intentional single fallback to gemini-3.5-flash-lite
        if config is not None:
            return client.models.generate_content(model=FALLBACK_MODEL, contents=contents, config=config)
        return client.models.generate_content(model=FALLBACK_MODEL, contents=contents)


def analyze_crop_image(
    image: Image.Image,
    api_key: str,
    growth_stage: str,
    weather: str,
    output_language: str,
) -> dict[str, Any]:
    """Call Gemini Vision with JPEG Part, response_mime_type='application/json', and fallback."""
    if not api_key:
        return {
            "success": False,
            "error": "AI Diagnosis service is not configured yet.",
            "is_config_missing": True,
            "data": None,
        }

    try:
        client = genai.Client(api_key=api_key)
        image_part = _encode_image_to_jpeg_part(image)
        prompt = _build_gemini_prompt(
            growth_stage=growth_stage,
            weather=weather,
            output_language=output_language,
        )

        response = _generate_with_model_fallback(
            client=client,
            contents=[image_part, prompt],
            config=types.GenerateContentConfig(response_mime_type="application/json"),
        )

        raw_text = _strip_json_fences(getattr(response, "text", "") or "")
        if not raw_text:
            raise ValueError("Empty response received from Gemini Vision API.")

        parsed_json = json.loads(raw_text)
        normalized = _normalize_diagnosis_dict(parsed_json)
        return {"success": True, "error": None, "is_config_missing": False, "data": normalized}

    except Exception as exc:  # noqa: BLE001
        return {
            "success": False,
            "error": f"AI Diagnosis Error: {exc}",
            "is_config_missing": False,
            "data": None,
        }


def ask_ai_agronomist(
    question: str,
    api_key: str,
    diagnosis: dict[str, Any],
    severity: SeverityAnalysis,
    spread_risk: SpreadRiskResult,
    growth_stage: str,
    weather: str,
    output_language: str,
) -> tuple[bool, str]:
    """Answer follow-up farmer questions grounded in the active diagnosis."""
    if not api_key:
        return False, "AI Diagnosis service is not configured yet."

    cleaned_q = (question or "").strip()
    if not cleaned_q:
        return False, "Please enter a question first."

    prompt = (
        "You are a helpful agricultural extension agronomist answering a farmer's follow-up question.\n\n"
        f"Active Diagnosis:\n"
        f"- Crop: {diagnosis.get('crop_name', 'Unknown')}\n"
        f"- Condition: {diagnosis.get('disease_name', 'Unknown')} ({diagnosis.get('pathogen_type', 'None')})\n"
        f"- Severity: {severity.infected_pct:.1f}% infected ({severity.severity_level}; "
        f"Chlorosis {severity.chlorosis_pct:.1f}%, Necrosis {severity.necrosis_pct:.1f}%)\n"
        f"- Spread Risk: {spread_risk.risk_level} ({spread_risk.risk_score}/100)\n"
        f"- Yield Impact Risk: {diagnosis.get('yield_loss_risk_pct', 0)}% | "
        f"Urgency: {diagnosis.get('action_urgency', 'Routine Monitoring')}\n"
        f"- Recommended Medicine: {diagnosis.get('recommended_medicine_name', 'None')} "
        f"({diagnosis.get('dosage_per_liter', 0)} {diagnosis.get('dosage_unit', 'ml')}/L)\n"
        f"- Field Context: Growth Stage = {growth_stage}, Weather = {weather}\n\n"
        f"Farmer Question: {cleaned_q}\n\n"
        f"Reply clearly in 3-5 practical sentences or bullet points in {output_language}. "
        "Include safety reminders if discussing sprays. Do not use emojis."
    )

    try:
        client = genai.Client(api_key=api_key)
        response = _generate_with_model_fallback(client=client, contents=prompt, config=None)
        answer = (getattr(response, "text", None) or "").strip()
        if not answer:
            return False, "AI Diagnosis Error: Received an empty response from the agronomist model."
        return True, answer
    except Exception as exc:  # noqa: BLE001
        return False, f"AI Diagnosis Error: {exc}"


# ---------------------------------------------------------------------------
# Stage 2: OpenCV-Free HSV Segmentation (Max 512x512, Neutral Bg Filtered)
# ---------------------------------------------------------------------------
def rgb_to_hsv_numpy(rgb_array: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB (uint8 HxWx3) to HSV conversion in pure NumPy."""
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


def _compute_interior_envelope(seed_mask: np.ndarray) -> np.ndarray:
    """Fill enclosed interior regions of the leaf silhouette via 4-way scanline projection."""
    from_left = np.maximum.accumulate(seed_mask, axis=1)
    from_right = np.maximum.accumulate(seed_mask[:, ::-1], axis=1)[:, ::-1]
    from_top = np.maximum.accumulate(seed_mask, axis=0)
    from_bottom = np.maximum.accumulate(seed_mask[::-1, :], axis=0)[::-1, :]
    return (from_left & from_right) & (from_top & from_bottom)


def _dilate_mask(mask: np.ndarray, radius: int = 5) -> np.ndarray:
    """Pure-NumPy morphological dilation to keep lesion spots anchored near leaf tissue."""
    dilated = mask.copy()
    for _ in range(radius):
        padded = np.pad(dilated, pad_width=1, mode="constant", constant_values=False)
        dilated = (
            padded[1:-1, 1:-1]
            | padded[:-2, 1:-1]
            | padded[2:, 1:-1]
            | padded[1:-1, :-2]
            | padded[1:-1, 2:]
            | padded[:-2, :-2]
            | padded[:-2, 2:]
            | padded[2:, :-2]
            | padded[2:, 2:]
        )
    return dilated


def _compute_mask_boundary(mask: np.ndarray) -> np.ndarray:
    """Extract a 1-pixel contour around diseased regions using NumPy shifts."""
    padded = np.pad(mask, pad_width=1, mode="constant", constant_values=False)
    interior = (
        padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return mask & (~interior)


def classify_severity(infected_pct: float) -> tuple[str, str]:
    """Map infected leaf area percentage to standard severity tier and color."""
    if infected_pct <= 5.0:
        return "Healthy", "#2D6A4F"
    if infected_pct <= 20.0:
        return "Mild", "#D9A404"
    if infected_pct <= 50.0:
        return "Moderate", "#E65100"
    return "Severe", "#C62828"


def assess_leaf_severity_xai(image: Image.Image) -> SeverityAnalysis:
    """Segment leaf pixels via HSV thresholds (max 512x512, neutral background filtered)."""
    rgb_img = ImageOps.exif_transpose(image).convert("RGB")
    rgb_img.thumbnail(MAX_CV_IMAGE_SIZE, Image.Resampling.BILINEAR)

    rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
    h, s, v = rgb_to_hsv_numpy(rgb_arr)

    neutral_bg = (s < 0.16) | (v < 0.06) | ((s < 0.22) & (v > 0.86))
    sky_or_blue_bg = (h >= 170.0) & (h <= 335.0)
    valid_plant_color = (~neutral_bg) & (~sky_or_blue_bg)

    healthy_mask = valid_plant_color & (h >= 66.0) & (h <= 166.0) & (s >= 0.17) & (v >= 0.12)
    chlorosis_mask = valid_plant_color & (h >= 34.0) & (h < 66.0) & (s >= 0.17) & (v >= 0.15)
    chromatic_necrosis = valid_plant_color & ((h < 34.0) | (h > 335.0)) & (s >= 0.17) & (v >= 0.09)

    leaf_anchor = healthy_mask | chlorosis_mask | chromatic_necrosis
    interior_mask = _compute_interior_envelope(leaf_anchor)
    near_leaf = _dilate_mask(healthy_mask | chlorosis_mask, radius=6)
    leaf_core = interior_mask & near_leaf

    dark_necrotic = leaf_core & (v >= 0.04) & (v < 0.23) & (s >= 0.08)
    pale_mildew = leaf_core & (v >= 0.60) & (v <= 0.85) & (s >= 0.08) & (s < 0.16)

    necrosis_mask = chromatic_necrosis | dark_necrotic | pale_mildew
    chlorosis_mask = chlorosis_mask & (~necrosis_mask)
    healthy_mask = healthy_mask & (~necrosis_mask) & (~chlorosis_mask)

    infected_mask = chlorosis_mask | necrosis_mask
    leaf_mask = healthy_mask | infected_mask

    total_image_pixels = int(rgb_arr.shape[0] * rgb_arr.shape[1])
    healthy_pixels = int(np.count_nonzero(healthy_mask))
    chlorosis_pixels = int(np.count_nonzero(chlorosis_mask))
    necrosis_pixels = int(np.count_nonzero(necrosis_mask))
    infected_pixels = chlorosis_pixels + necrosis_pixels
    total_leaf_pixels = healthy_pixels + infected_pixels

    if total_leaf_pixels > 0:
        safe_total = max(total_leaf_pixels, 1)
        chlorosis_pct = round((chlorosis_pixels / safe_total) * 100.0, 2)
        necrosis_pct = round((necrosis_pixels / safe_total) * 100.0, 2)
        infected_pct = round((infected_pixels / safe_total) * 100.0, 2)
        healthy_pct = round(max(0.0, 100.0 - infected_pct), 2)
    else:
        chlorosis_pct = 0.0
        necrosis_pct = 0.0
        infected_pct = 0.0
        healthy_pct = 0.0

    severity_level, severity_color = classify_severity(infected_pct)

    # Visual 2: Binary Lesion Mask
    binary_arr = np.full_like(rgb_arr, fill_value=14, dtype=np.uint8)
    binary_arr[healthy_mask] = np.array([34, 54, 40], dtype=np.uint8)
    binary_arr[infected_mask] = np.array([255, 255, 255], dtype=np.uint8)
    binary_mask_image = Image.fromarray(binary_arr, mode="RGB")

    # Visual 3: Semi-transparent Red / Yellow / Green Severity Heatmap Overlay
    base_float = rgb_arr.astype(np.float32)
    heatmap = np.zeros_like(base_float)

    bg_mask = ~leaf_mask
    gray_bg = np.mean(base_float, axis=-1, keepdims=True) * 0.42 + 88.0
    heatmap[bg_mask] = np.repeat(gray_bg, 3, axis=-1)[bg_mask]

    green_tint = np.array([46.0, 160.0, 67.0], dtype=np.float32)
    heatmap[healthy_mask] = base_float[healthy_mask] * 0.65 + green_tint * 0.35

    yellow_tint = np.array([251.0, 192.0, 45.0], dtype=np.float32)
    heatmap[chlorosis_mask] = base_float[chlorosis_mask] * 0.42 + yellow_tint * 0.58

    red_tint = np.array([229.0, 48.0, 48.0], dtype=np.float32)
    heatmap[necrosis_mask] = base_float[necrosis_mask] * 0.32 + red_tint * 0.68

    lesion_border = _compute_mask_boundary(infected_mask)
    heatmap[lesion_border] = np.array([255.0, 235.0, 59.0], dtype=np.float32)

    heatmap_overlay_image = Image.fromarray(np.clip(heatmap, 0, 255).astype(np.uint8), mode="RGB")

    return SeverityAnalysis(
        total_image_pixels=total_image_pixels,
        total_leaf_pixels=total_leaf_pixels,
        healthy_pixels=healthy_pixels,
        chlorosis_pixels=chlorosis_pixels,
        necrosis_pixels=necrosis_pixels,
        infected_pixels=infected_pixels,
        healthy_pct=healthy_pct,
        chlorosis_pct=chlorosis_pct,
        necrosis_pct=necrosis_pct,
        infected_pct=infected_pct,
        severity_level=severity_level,
        severity_color=severity_color,
        original_resized=rgb_img,
        binary_mask_image=binary_mask_image,
        heatmap_overlay_image=heatmap_overlay_image,
    )


# ---------------------------------------------------------------------------
# Stage 3: Context-Aware Spread Risk & Smart Spray Tank Calculator
# ---------------------------------------------------------------------------
def compute_spread_risk(
    infected_pct: float,
    weather: str,
    pathogen_type: str,
    growth_stage: str,
) -> SpreadRiskResult:
    """Compute Disease Spread Risk (Low / Moderate / High / Critical)."""
    if pathogen_type == "None" and infected_pct <= 5.0:
        return SpreadRiskResult(
            risk_level="Low",
            risk_score=8,
            risk_color="#2D6A4F",
            rationale="Crop foliage is healthy; continue routine field scouting.",
        )

    severity_pts = min(50.0, infected_pct * 0.72)
    weather_matrix: dict[str, dict[str, int]] = {
        "Fungal": {"Heavy Rain/Wet": 34, "Warm & Humid": 28, "Cool & Damp": 20, "Dry & Sunny": 6},
        "Bacterial": {"Heavy Rain/Wet": 35, "Warm & Humid": 26, "Cool & Damp": 15, "Dry & Sunny": 7},
        "Viral": {"Dry & Sunny": 25, "Warm & Humid": 20, "Cool & Damp": 10, "Heavy Rain/Wet": 8},
        "Pest": {"Dry & Sunny": 26, "Warm & Humid": 24, "Cool & Damp": 10, "Heavy Rain/Wet": 8},
        "Nutrient Deficiency": {"Heavy Rain/Wet": 12, "Warm & Humid": 8, "Cool & Damp": 8, "Dry & Sunny": 6},
        "None": {"Heavy Rain/Wet": 12, "Warm & Humid": 10, "Cool & Damp": 8, "Dry & Sunny": 4},
    }
    env_pts = weather_matrix.get(pathogen_type, weather_matrix["Fungal"]).get(weather, 12)
    stage_pts = {"Seedling": 14, "Flowering": 11, "Fruiting": 8, "Vegetative": 6}.get(growth_stage, 6)

    score = int(round(min(100.0, max(5.0, severity_pts + env_pts + stage_pts))))
    if score >= 75:
        level, color = "Critical", "#B71C1C"
    elif score >= 50:
        level, color = "High", "#E65100"
    elif score >= 25:
        level, color = "Moderate", "#D9A404"
    else:
        level, color = "Low", "#2D6A4F"

    rationale = (
        f"Based on {infected_pct:.1f}% infected leaf area, {pathogen_type.lower()} dynamics under "
        f"'{weather}' weather, and {growth_stage.lower()} stage."
    )
    return SpreadRiskResult(risk_level=level, risk_score=score, risk_color=color, rationale=rationale)


def compute_spray_plan(
    field_acres: float,
    tank_size_liters: float,
    growth_stage: str,
    dosage_per_liter: float,
    dosage_unit: str,
) -> dict[str, Any]:
    """Calculate total water volume, sprayer tanks needed, and total medicine quantity."""
    water_per_acre = WATER_LITERS_PER_ACRE.get(growth_stage, 150.0)
    total_water_l = round(field_acres * water_per_acre, 1)
    safe_tank = max(1.0, tank_size_liters)
    exact_tanks = total_water_l / safe_tank
    whole_tanks = int(math.ceil(exact_tanks))
    dose_per_tank = round(dosage_per_liter * safe_tank, 1)
    total_medicine = round(dosage_per_liter * total_water_l, 1)

    if dosage_unit == "g" and total_medicine >= 1000.0:
        total_med_display = f"{total_medicine / 1000.0:.2f} kg ({total_medicine:.0f} g)"
    elif dosage_unit == "ml" and total_medicine >= 1000.0:
        total_med_display = f"{total_medicine / 1000.0:.2f} L ({total_medicine:.0f} ml)"
    else:
        total_med_display = f"{total_medicine:.1f} {dosage_unit}"

    return {
        "water_per_acre": water_per_acre,
        "total_water_l": total_water_l,
        "exact_tanks": round(exact_tanks, 1),
        "whole_tanks": whole_tanks,
        "dose_per_tank": dose_per_tank,
        "total_medicine": total_medicine,
        "total_med_display": total_med_display,
        "dosage_per_liter": dosage_per_liter,
        "dosage_unit": dosage_unit,
    }


# ---------------------------------------------------------------------------
# Stage 4: 3 Synthetic Demo Leaf Samples (Healthy, Mild, Severe)
# ---------------------------------------------------------------------------
def _build_base_leaf(width: int = 560, height: int = 440, seed: int = 42) -> tuple[Image.Image, np.ndarray]:
    """Generate a realistic ovate leaf with serrated edge, midrib, and veins."""
    rng = np.random.default_rng(seed)
    canvas = Image.new("RGB", (width, height), (244, 246, 240))
    mask = Image.new("L", (width, height), 0)
    mask_draw = ImageDraw.Draw(mask)

    cx, cy = width * 0.52, height * 0.50
    rx, ry = width * 0.34, height * 0.25

    points: list[tuple[float, float]] = []
    for i in range(180):
        theta = (2.0 * math.pi * i) / 180
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        taper = 1.0 - 0.32 * max(0.0, cos_t)
        serration = 1.0 + 0.035 * math.sin(theta * 24.0)
        points.append((cx + rx * cos_t * serration, cy + ry * sin_t * taper * serration))

    mask_draw.polygon(points, fill=255)
    leaf_mask_arr = np.asarray(mask, dtype=np.uint8) > 127

    _, xx = np.mgrid[0:height, 0:width]
    grad = ((xx - (cx - rx)) / max(1.0, 2.0 * rx)) * 14.0
    noise = rng.normal(0.0, 4.5, size=(height, width))

    arr = np.asarray(canvas, dtype=np.float32).copy()
    arr[leaf_mask_arr, 0] = np.clip(52.0 + grad[leaf_mask_arr] * 0.4 + noise[leaf_mask_arr], 30, 120)
    arr[leaf_mask_arr, 1] = np.clip(138.0 + grad[leaf_mask_arr] * 0.8 + noise[leaf_mask_arr], 95, 195)
    arr[leaf_mask_arr, 2] = np.clip(48.0 + noise[leaf_mask_arr] * 0.6, 25, 100)

    leaf_img = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(leaf_img)
    draw.polygon(
        [(cx - rx - 46, cy + 6), (cx - rx + 10, cy + 2), (cx - rx + 10, cy - 5), (cx - rx - 46, cy - 2)],
        fill=(84, 130, 58),
    )
    draw.line([(cx - rx + 4, cy), (cx + rx - 10, cy)], fill=(128, 178, 86), width=5)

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
    """Paint a biological lesion spot with chlorotic halo and necrotic core."""
    draw.ellipse([x - rx * 1.35, y - ry * 1.35, x + rx * 1.35, y + ry * 1.35], fill=halo_color)
    draw.ellipse([x - rx, y - ry, x + rx, y + ry], fill=core_color)
    if ring_color is not None:
        draw.ellipse([x - rx * 0.55, y - ry * 0.55, x + rx * 0.55, y + ry * 0.55], fill=ring_color)


@st.cache_data(show_spinner=False)
def generate_sample_leaf(sample_key: SampleKey) -> Image.Image:
    """Create 3 repeatable demo leaves (Healthy, Mild, Severe) cleanly with Pillow + NumPy."""
    if sample_key == "healthy":
        leaf_img, _ = _build_base_leaf(seed=101)
        return leaf_img.filter(ImageFilter.SMOOTH_MORE)

    if sample_key == "mild_blight":
        leaf_img, leaf_mask = _build_base_leaf(seed=202)
        overlay = leaf_img.copy()
        draw = ImageDraw.Draw(overlay)
        # 3 localized lesions (~10-14% leaf area -> Mild severity band)
        for lx, ly, rx, ry in [
            (235, 180, 21, 18),
            (320, 250, 23, 19),
            (365, 192, 18, 15),
        ]:
            _paint_spot(draw, lx, ly, rx, ry, (212, 188, 54), (112, 66, 36), (78, 44, 24))
        combined = np.where(leaf_mask[..., None], np.asarray(overlay), np.asarray(leaf_img))
        return Image.fromarray(combined.astype(np.uint8), mode="RGB").filter(ImageFilter.SMOOTH)

    leaf_img, leaf_mask = _build_base_leaf(seed=303)
    overlay = leaf_img.copy()
    draw = ImageDraw.Draw(overlay)
    draw.ellipse([150, 125, 445, 315], fill=(196, 172, 48))

    rng = np.random.default_rng(303)
    for _ in range(38):
        _paint_spot(
            draw,
            float(rng.uniform(145, 435)),
            float(rng.uniform(135, 305)),
            float(rng.uniform(14, 30)),
            float(rng.uniform(12, 24)),
            (208, 146, 38),
            (148, 62, 26),
            (92, 38, 18),
        )
    combined = np.where(leaf_mask[..., None], np.asarray(overlay), np.asarray(leaf_img))
    return Image.fromarray(combined.astype(np.uint8), mode="RGB").filter(ImageFilter.SMOOTH)


# ---------------------------------------------------------------------------
# Stage 5: Plotly Visualizations (Transparent + Dark Text #14241C)
# ---------------------------------------------------------------------------
def create_severity_gauge(infected_pct: float, severity_level: str) -> go.Figure:
    """Create a color-coded Severity Gauge chart."""
    color_map = {"Healthy": "#2D6A4F", "Mild": "#D9A404", "Moderate": "#E65100", "Severe": "#C62828"}
    bar_color = color_map.get(severity_level, "#2D6A4F")

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=infected_pct,
            number={"suffix": "%", "font": {"size": 32, "color": "#14241C"}},
            title={
                "text": (
                    f"<b>Infected Leaf Area</b><br>"
                    f"<span style='font-size:0.85em;color:{bar_color}'>Severity: {severity_level}</span>"
                ),
                "font": {"size": 15, "color": "#14241C"},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": "#14241C",
                    "tickfont": {"color": "#14241C"},
                },
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "rgba(255, 255, 255, 0.85)",
                "borderwidth": 1,
                "bordercolor": "rgba(27, 67, 50, 0.25)",
                "steps": [
                    {"range": [0, 5], "color": "#D8F3DC"},
                    {"range": [5, 20], "color": "#FFF3CD"},
                    {"range": [20, 50], "color": "#FFE0B2"},
                    {"range": [50, 100], "color": "#FFCDD2"},
                ],
                "threshold": {"line": {"color": "#14241C", "width": 3}, "thickness": 0.8, "value": infected_pct},
            },
        )
    )
    fig.update_layout(
        height=270,
        margin=dict(l=20, r=20, t=55, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif", color="#14241C"),
    )
    return fig


def create_pixel_composition_chart(
    healthy_pct: float,
    chlorosis_pct: float,
    necrosis_pct: float,
) -> go.Figure:
    """Create a Plotly Donut chart breaking down Healthy Green, Chlorosis, and Necrosis."""
    labels = ["Healthy Green Tissue", "Chlorosis / Yellowing", "Necrosis / Browning"]
    values = [healthy_pct, chlorosis_pct, necrosis_pct]
    colors = ["#2D6A4F", "#FBC02D", "#D32F2F"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.52,
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="percent",
                hovertemplate="%{label}: %{value:.2f}%<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title={"text": "<b>Leaf Pixel Composition</b>", "x": 0.5, "font": {"size": 15, "color": "#14241C"}},
        height=270,
        margin=dict(l=16, r=16, t=42, b=16),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.05,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color="#14241C"),
        ),
        font=dict(family="sans-serif", color="#14241C"),
    )
    return fig


def create_history_analytics_charts(df: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    """Create severity trend chart and pathogen distribution chart for Field History."""
    trend_fig = go.Figure()
    trend_fig.add_trace(
        go.Bar(
            x=df["Scan #"],
            y=df["Infected Area (%)"],
            name="Infected Area (%)",
            marker_color="#D84315",
            text=df["Disease"],
            textfont=dict(color="#14241C"),
            hovertemplate="Scan %{x}<br>Crop: %{customdata}<br>Infected: %{y:.1f}%<extra></extra>",
            customdata=df["Crop"],
        )
    )
    trend_fig.add_trace(
        go.Scatter(
            x=df["Scan #"],
            y=df["Risk Score"],
            name="Spread Risk Score",
            mode="lines+markers",
            line=dict(color="#1B4332", width=3),
            hovertemplate="Scan %{x}<br>Risk Score: %{y}/100<extra></extra>",
        )
    )
    trend_fig.update_layout(
        title=dict(text="<b>Severity & Spread Risk Across Field Scans</b>", font=dict(size=15, color="#14241C")),
        height=310,
        margin=dict(l=24, r=24, t=46, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.68)",
        font=dict(family="sans-serif", color="#14241C"),
        xaxis=dict(
            title=dict(text="Scan Sequence", font=dict(color="#14241C")),
            tickfont=dict(color="#14241C"),
            gridcolor="rgba(27,67,50,0.12)",
        ),
        yaxis=dict(
            range=[0, 105],
            title=dict(text="Score / Percentage", font=dict(color="#14241C")),
            tickfont=dict(color="#14241C"),
            gridcolor="rgba(27,67,50,0.12)",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#14241C"),
        ),
    )

    pathogen_counts = df["Pathogen"].value_counts()
    dist_fig = go.Figure(
        data=[
            go.Pie(
                labels=pathogen_counts.index.tolist(),
                values=pathogen_counts.values.tolist(),
                hole=0.45,
                marker=dict(
                    colors=["#2D6A4F", "#E65100", "#D9A404", "#8C6239", "#C62828", "#40916C"],
                    line=dict(color="#FFFFFF", width=2),
                ),
            )
        ]
    )
    dist_fig.update_layout(
        title=dict(text="<b>Pathogen Category Distribution</b>", font=dict(size=15, color="#14241C")),
        height=310,
        margin=dict(l=20, r=20, t=46, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif", color="#14241C"),
        legend=dict(font=dict(color="#14241C")),
    )
    return trend_fig, dist_fig


# ---------------------------------------------------------------------------
# Stage 6: Exportable PDF Report Generator (fpdf2 + tempfile + latin-1 safe)
# ---------------------------------------------------------------------------
def sanitize_pdf_text(text: Any, fallback: str = "") -> str:
    """Sanitize arbitrary text cleanly to Latin-1 using replace so PDF never crashes."""
    raw = str(text or "")
    for src, target in _UNICODE_REPLACEMENTS.items():
        raw = raw.replace(src, target)
    normalized = unicodedata.normalize("NFKD", raw)
    cleaned = normalized.encode("latin-1", "replace").decode("latin-1").strip()
    return cleaned if cleaned else fallback


class _CropReportPDF(FPDF):
    """Branded agricultural PDF report layout."""

    def header(self) -> None:
        self.set_fill_color(27, 67, 50)
        self.rect(0, 0, 210, 24, style="F")
        self.set_xy(12, 6)
        self.set_font("helvetica", "B", 13)
        self.set_text_color(255, 255, 255)
        self.cell(0, 6, "Crop Disease Diagnosis, XAI Severity & Spray Advisory Report", new_x="LMARGIN", new_y="NEXT")
        self.set_x(12)
        self.set_font("helvetica", "", 9)
        self.set_text_color(224, 240, 227)
        self.cell(0, 5, "AI-Based Crop Disease Detection, Severity Assessment & Smart Advisory System")
        self.ln(16)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("helvetica", "I", 8)
        self.set_text_color(100, 115, 102)
        self.cell(
            0,
            8,
            f"Farmer Advisory & BSc Data Science Decision-Support Report | Page {self.page_no()}",
            align="C",
        )


def _pdf_section_heading(pdf: _CropReportPDF, title: str) -> None:
    pdf.ln(3)
    pdf.set_fill_color(232, 243, 236)
    pdf.set_text_color(20, 36, 28)
    pdf.set_font("helvetica", "B", 11)
    pdf.cell(0, 8, sanitize_pdf_text(f"  {title}"), fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)


def _pdf_bullets(pdf: _CropReportPDF, items: list[str], fallback: str) -> None:
    pdf.set_font("helvetica", "", 9.5)
    pdf.set_text_color(20, 36, 28)
    clean_items = [sanitize_pdf_text(item) for item in (items or [])]
    clean_items = [item for item in clean_items if item]
    if not clean_items:
        clean_items = [sanitize_pdf_text(fallback)]
    for item in clean_items:
        pdf.set_x(14)
        pdf.multi_cell(0, 5.5, f"- {item}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)


def _pick_pdf_advisory(diagnosis: dict[str, Any], output_language: str) -> tuple[dict[str, Any], bool]:
    """Use English fallback advisory when localized text is non-Latin (Hindi/Marathi)."""
    if output_language == "English":
        return diagnosis, False

    fallback = diagnosis.get("english_advisory_for_pdf") or {}
    if fallback.get("immediate_actions") or fallback.get("organic_remedies") or fallback.get("root_cause_explanation"):
        return fallback, True

    return diagnosis, True


def generate_pdf_report(
    diagnosis: dict[str, Any],
    severity: SeverityAnalysis,
    spread_risk: SpreadRiskResult,
    spray_plan: dict[str, Any],
    growth_stage: str,
    weather: str,
    field_acres: float,
    tank_size_liters: float,
    output_language: str,
) -> bytes:
    """Build an A4 PDF report using tempfile for safe image embedding."""
    pdf = _CropReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pdf.set_font("helvetica", "", 9)
    pdf.set_text_color(70, 88, 76)
    pdf.cell(
        0,
        6,
        sanitize_pdf_text(
            f"Generated: {timestamp} | Stage: {growth_stage} | Weather: {weather} | Field: {field_acres} Acres"
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )

    advisory_src, used_english_mirror = _pick_pdf_advisory(diagnosis, output_language)
    if used_english_mirror:
        pdf.set_font("helvetica", "I", 8.5)
        pdf.set_text_color(120, 85, 25)
        pdf.multi_cell(
            0,
            5,
            sanitize_pdf_text(
                f"Note: {output_language} advisory is rendered in English below for universal Latin-1 PDF compatibility."
            ),
            new_x="LMARGIN",
            new_y="NEXT",
        )

    _pdf_section_heading(pdf, "1. Diagnostic, Severity & Risk Summary")
    med_name = sanitize_pdf_text(
        advisory_src.get("recommended_medicine_name") or diagnosis.get("recommended_medicine_name", "No spray required"),
        "No spray required",
    )
    dose_val = float(diagnosis.get("dosage_per_liter", 0.0))
    dose_unit = diagnosis.get("dosage_unit", "ml")
    phi_days = int(diagnosis.get("pre_harvest_interval_days", 0))

    summary_rows = [
        ("Crop Identified", diagnosis.get("crop_name", "Unknown")),
        ("Detected Condition", diagnosis.get("disease_name", "Unknown")),
        ("Pathogen Type", diagnosis.get("pathogen_type", "None")),
        ("AI Confidence", f"{diagnosis.get('confidence_label', 'N/A')} ({diagnosis.get('confidence_score', 0)}%)"),
        ("Severity Classification", f"{severity.severity_level} ({severity.infected_pct:.2f}% infected)"),
        (
            "Leaf Tissue Breakdown",
            f"Healthy: {severity.healthy_pct:.1f}% | Chlorosis: {severity.chlorosis_pct:.1f}% | Necrosis: {severity.necrosis_pct:.1f}%",
        ),
        ("Spread Risk", f"{spread_risk.risk_level} ({spread_risk.risk_score}/100)"),
        ("Est. Yield Impact Risk", f"{diagnosis.get('yield_loss_risk_pct', 0)}%"),
        ("Action Urgency", diagnosis.get("action_urgency", "Routine Monitoring")),
    ]
    for label, val in summary_rows:
        pdf.set_x(12)
        pdf.set_font("helvetica", "B", 9.5)
        pdf.set_fill_color(247, 250, 247)
        pdf.set_text_color(20, 36, 28)
        pdf.cell(62, 6.5, sanitize_pdf_text(label), border=1, fill=True)
        pdf.set_font("helvetica", "", 9.5)
        pdf.cell(124, 6.5, sanitize_pdf_text(val, "N/A"), border=1, new_x="LMARGIN", new_y="NEXT")

    _pdf_section_heading(pdf, "2. Why It Happens (Root Cause)")
    root_cause = sanitize_pdf_text(
        advisory_src.get("root_cause_explanation") or diagnosis.get("root_cause_explanation", ""),
        "Condition linked to environmental moisture, crop susceptibility, and field pathogen presence.",
    )
    pdf.set_x(14)
    pdf.set_font("helvetica", "", 9.5)
    pdf.set_text_color(20, 36, 28)
    pdf.multi_cell(0, 5.5, root_cause, new_x="LMARGIN", new_y="NEXT")

    _pdf_section_heading(pdf, "3. Explainable AI (XAI) Leaf Analysis")
    orig_img = severity.original_resized.convert("RGB")
    heat_img = severity.heatmap_overlay_image.convert("RGB")
    aspect = orig_img.height / max(1.0, float(orig_img.width))
    box_w = 86.0
    box_h = box_w * aspect
    if box_h > 62.0:
        box_h = 62.0
        box_w = box_h / max(0.2, aspect)

    if pdf.get_y() + box_h + 18 > 275:
        pdf.add_page()

    img_y = pdf.get_y() + 1
    left_x = 14.0
    right_x = 110.0

    with tempfile.TemporaryDirectory() as tmpdir:
        orig_path = os.path.join(tmpdir, "original_leaf.png")
        heat_path = os.path.join(tmpdir, "heatmap_leaf.png")
        orig_img.save(orig_path, format="PNG")
        heat_img.save(heat_path, format="PNG")
        pdf.image(orig_path, x=left_x, y=img_y, w=box_w, h=box_h)
        pdf.image(heat_path, x=right_x, y=img_y, w=box_w, h=box_h)

    pdf.set_y(img_y + box_h + 1.5)
    pdf.set_font("helvetica", "I", 8.5)
    pdf.set_text_color(70, 88, 76)
    pdf.set_x(left_x)
    pdf.cell(box_w, 5, "Original Crop Leaf Image", align="C")
    pdf.set_x(right_x)
    pdf.cell(box_w, 5, "Severity Heatmap Overlay (Red/Yellow/Green)", align="C", new_x="LMARGIN", new_y="NEXT")

    _pdf_section_heading(pdf, f"4. Smart Spray Dosage Plan ({field_acres} Acres, {tank_size_liters:.0f}L Tank)")
    spray_rows = [
        ("Recommended Medicine", med_name),
        ("Dosage per Liter", f"{dose_val:.1f} {dose_unit}/L" if dose_val > 0 else "No chemical spray needed"),
        ("Total Water Needed", f"{spray_plan['total_water_l']:.0f} Liters ({spray_plan['whole_tanks']} tanks of {tank_size_liters:.0f}L)"),
        (
            "Medicine Quantity",
            f"{spray_plan['dose_per_tank']:.1f} {dose_unit} per tank | Total: {spray_plan['total_med_display']}"
            if dose_val > 0
            else "0 (Healthy / Non-chemical management)",
        ),
        ("Harvest Safety (PHI)", f"Wait {phi_days} days after spraying before harvest" if phi_days > 0 else "Standard hygiene applies"),
    ]
    for label, val in spray_rows:
        pdf.set_x(12)
        pdf.set_font("helvetica", "B", 9.5)
        pdf.set_fill_color(247, 250, 247)
        pdf.set_text_color(20, 36, 28)
        pdf.cell(62, 6.5, sanitize_pdf_text(label), border=1, fill=True)
        pdf.set_font("helvetica", "", 9.5)
        pdf.cell(124, 6.5, sanitize_pdf_text(val, "N/A"), border=1, new_x="LMARGIN", new_y="NEXT")

    _pdf_section_heading(pdf, "5. Immediate Action (Today)")
    _pdf_bullets(pdf, advisory_src.get("immediate_actions", []), "Continue regular field scouting and clean irrigation.")

    _pdf_section_heading(pdf, "6. Low-Cost Organic & Home Remedies")
    _pdf_bullets(pdf, advisory_src.get("organic_remedies", []), "Maintain organic compost and neem-based preventive care.")

    _pdf_section_heading(pdf, "7. Chemical Treatment & Harvest Safety")
    _pdf_bullets(pdf, advisory_src.get("chemical_treatments", []), "No chemical spray required at this stage.")
    warning_txt = sanitize_pdf_text(advisory_src.get("chemical_safety_warning", ""))
    if warning_txt:
        pdf.set_x(12)
        pdf.set_fill_color(254, 243, 199)
        pdf.set_text_color(102, 77, 3)
        pdf.set_font("helvetica", "B", 8.5)
        pdf.multi_cell(186, 5.5, f"SAFETY WARNING: {warning_txt}", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

    _pdf_section_heading(pdf, "8. Future Prevention")
    _pdf_bullets(pdf, advisory_src.get("prevention_tips", []), "Practice crop rotation and maintain optimal plant spacing.")

    return bytes(pdf.output())


# ---------------------------------------------------------------------------
# Stage 7: Misty Forest Theme CSS & UI Helpers (Light & Dark Mode Safe)
# ---------------------------------------------------------------------------
def _inject_custom_css() -> None:
    """Apply Misty Forest & Sage-Teal theme with 100% Light/Dark Mode contrast protection."""
    st.markdown(
        """
        <style>
            /* 1. Misty Forest & Sage-Teal Gradient Background */
            .stApp {
                background-color: #C7DDD2;
                background-image:
                    radial-gradient(at 14% 16%, rgba(45, 106, 79, 0.22) 0px, transparent 50%),
                    radial-gradient(at 86% 82%, rgba(27, 67, 50, 0.18) 0px, transparent 52%),
                    linear-gradient(135deg, #D2E5DC 0%, #BBD6CA 50%, #DCE8E0 100%);
                background-attachment: fixed;
                color: #14241C;
            }
            [data-testid="stHeader"] {
                background: rgba(210, 229, 220, 0.72) !important;
                backdrop-filter: blur(8px);
                -webkit-backdrop-filter: blur(8px);
            }
            [data-testid="stHeader"] button,
            [data-testid="stHeader"] svg {
                color: #14241C !important;
                fill: #14241C !important;
            }

            /* 2. High-Contrast Dark Text Across Page */
            .stApp [data-testid="stMarkdownContainer"] p,
            .stApp [data-testid="stMarkdownContainer"] li,
            .stApp [data-testid="stCaptionContainer"] p,
            .stApp [data-testid="stWidgetLabel"] label,
            .stApp [data-testid="stWidgetLabel"] p,
            .stApp [data-testid="stImageCaption"],
            .stApp [data-testid="stRadio"] label,
            .stApp [data-testid="stRadio"] p,
            .stApp [data-testid="stRadio"] span {
                color: #14241C !important;
            }
            .stApp [data-testid="stMarkdownContainer"] h1,
            .stApp [data-testid="stMarkdownContainer"] h2,
            .stApp [data-testid="stMarkdownContainer"] h3,
            .stApp [data-testid="stMarkdownContainer"] h4 {
                color: #1B4332 !important;
            }

            /* Inline code badges */
            .stApp code,
            [data-testid="stSidebar"] code {
                background-color: #D8E8DF !important;
                color: #14241C !important;
                border: 1px solid rgba(27, 67, 50, 0.22) !important;
                padding: 0.12rem 0.40rem !important;
                border-radius: 6px !important;
                font-weight: 600 !important;
            }

            /* 3. Forest Emerald Hero Banner — Crisp White Text Forced */
            .stApp .hero-banner {
                background: linear-gradient(135deg, #163829 0%, #1B4332 55%, #2D6A4F 100%) !important;
                color: #FFFFFF !important;
                padding: 1.5rem 1.95rem;
                border-radius: 16px;
                margin-bottom: 1.2rem;
                box-shadow: 0 12px 30px rgba(20, 36, 28, 0.22);
                border: 1px solid rgba(255, 255, 255, 0.20);
            }
            .stApp .hero-banner h1,
            .stApp [data-testid="stMarkdownContainer"] .hero-banner h1 {
                margin: 0;
                font-size: 1.8rem;
                font-weight: 700;
                color: #FFFFFF !important;
            }
            .stApp .hero-banner p,
            .stApp [data-testid="stMarkdownContainer"] .hero-banner p,
            .stApp .hero-banner span {
                margin: 0.45rem 0 0 0;
                font-size: 0.97rem;
                color: #FFFFFF !important;
            }

            /* 4. Warm-Ivory Cards */
            .metric-card,
            .advisory-box,
            .method-card,
            .qa-card,
            .root-cause-card {
                background: rgba(250, 252, 250, 0.94) !important;
                backdrop-filter: blur(10px);
                -webkit-backdrop-filter: blur(10px);
                border: 1px solid rgba(27, 67, 50, 0.20);
                border-radius: 12px;
                box-shadow: 0 8px 22px rgba(20, 36, 28, 0.08);
                color: #14241C !important;
            }
            .metric-card {
                border-left: 5px solid #2D6A4F;
                padding: 0.95rem 1.05rem;
                height: 100%;
            }
            .metric-label {
                font-size: 0.74rem;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: #365243 !important;
                font-weight: 700;
                margin-bottom: 0.22rem;
            }
            .metric-value {
                font-size: 1.16rem;
                font-weight: 700;
                color: #14241C !important;
                line-height: 1.25;
            }
            .metric-sub {
                font-size: 0.8rem;
                color: #365243 !important;
                margin-top: 0.22rem;
            }
            .root-cause-card {
                border-left: 5px solid #8C6239;
                padding: 1rem 1.25rem;
                margin-top: 0.55rem;
            }
            .root-cause-title {
                font-size: 0.85rem;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                font-weight: 700;
                color: #6B4423 !important;
                margin-bottom: 0.3rem;
            }
            .root-cause-body {
                color: #14241C !important;
                line-height: 1.55;
                font-size: 0.96rem;
            }
            .advisory-box {
                padding: 1.1rem 1.3rem;
                margin-top: 0.35rem;
            }
            .advisory-box ul { margin: 0.2rem 0 0 1.15rem; padding: 0; }
            .advisory-box li {
                margin-bottom: 0.48rem;
                color: #14241C !important;
                line-height: 1.52;
            }
            .qa-card {
                padding: 1rem 1.2rem;
                margin-bottom: 0.7rem;
                border-left: 4px solid #1B4332;
            }
            .qa-question {
                font-weight: 700;
                color: #1B4332 !important;
                margin-bottom: 0.35rem;
            }
            .qa-answer {
                color: #14241C !important;
                line-height: 1.52;
            }
            .section-title {
                font-size: 1.14rem;
                font-weight: 700;
                color: #1B4332 !important;
                margin-top: 0.7rem;
                margin-bottom: 0.6rem;
            }
            .method-card {
                padding: 1.25rem;
                height: 100%;
                margin-bottom: 0.85rem;
            }
            .method-card h4 {
                color: #1B4332 !important;
                margin-top: 0;
                margin-bottom: 0.45rem;
            }
            .method-card p, .method-card li {
                color: #14241C !important;
                line-height: 1.55;
            }

            /* 5. Sidebar Styling */
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #EBF3EE 0%, #D7E7DE 58%, #CBE0D5 100%) !important;
                border-right: 1px solid rgba(27, 67, 50, 0.22);
            }
            [data-testid="stSidebar"] p,
            [data-testid="stSidebar"] li,
            [data-testid="stSidebar"] span,
            [data-testid="stSidebar"] label,
            [data-testid="stSidebar"] div {
                color: #14241C !important;
            }
            [data-testid="stSidebar"] h1,
            [data-testid="stSidebar"] h2,
            [data-testid="stSidebar"] h3 {
                color: #1B4332 !important;
            }
            [data-testid="stSidebar"] [data-testid="stMetric"] {
                background: rgba(250, 252, 250, 0.94);
                border: 1px solid rgba(27, 67, 50, 0.18);
                border-radius: 10px;
                padding: 0.65rem 0.85rem;
            }

            /* 6. File Uploader, Camera, Inputs & Dropdowns */
            [data-testid="stFileUploader"],
            [data-testid="stCameraInput"] {
                background: rgba(250, 252, 250, 0.94) !important;
                backdrop-filter: blur(10px);
                border: 1px solid rgba(27, 67, 50, 0.20) !important;
                border-radius: 14px !important;
                padding: 0.85rem !important;
                box-shadow: 0 8px 22px rgba(20, 36, 28, 0.06);
            }
            [data-testid="stFileUploaderDropzone"] {
                background: #F4F9F6 !important;
                border: 1.5px dashed rgba(27, 67, 50, 0.42) !important;
                border-radius: 10px !important;
            }
            [data-testid="stFileUploader"] *,
            [data-testid="stFileUploaderDropzone"] *,
            [data-testid="stCameraInput"] * {
                color: #14241C !important;
            }
            [data-testid="stFileUploaderDropzone"] button,
            [data-testid="stFileUploaderDropzone"] button *,
            [data-testid="stCameraInput"] button,
            [data-testid="stCameraInput"] button * {
                background: #1B4332 !important;
                color: #FFFFFF !important;
                border-color: #1B4332 !important;
                border-radius: 8px !important;
                font-weight: 600 !important;
            }

            [data-baseweb="select"],
            [data-baseweb="select"] > div,
            [data-baseweb="select"] div,
            [data-baseweb="base-input"],
            [data-baseweb="base-input"] > div,
            [data-baseweb="input"],
            [data-baseweb="input"] > div,
            [data-testid="stNumberInput"] > div,
            [data-testid="stNumberInput"] input {
                background-color: #FAFDFB !important;
                color: #14241C !important;
            }
            [data-baseweb="select"] > div,
            [data-baseweb="input"] > div,
            [data-testid="stNumberInput"] > div {
                border: 1px solid rgba(27, 67, 50, 0.30) !important;
                border-radius: 9px !important;
            }
            [data-baseweb="select"] *,
            [data-baseweb="input"] input,
            .stTextInput input,
            [data-testid="stNumberInput"] * {
                color: #14241C !important;
                -webkit-text-fill-color: #14241C !important;
                caret-color: #14241C !important;
            }
            [data-baseweb="select"] svg,
            [data-testid="stNumberInput"] svg {
                fill: #14241C !important;
                color: #14241C !important;
            }
            [data-baseweb="popover"],
            [role="listbox"],
            [role="listbox"] li {
                background-color: #FAFDFB !important;
                color: #14241C !important;
            }
            [role="listbox"] li:hover {
                background-color: #D8E8DF !important;
            }

            /* 7. Dark-Green Buttons with Crisp White Text (#FFFFFF !important) */
            .stButton > button,
            .stDownloadButton > button,
            [data-testid="stFormSubmitButton"] button {
                background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 100%) !important;
                color: #FFFFFF !important;
                border: 1px solid #1B4332 !important;
                border-radius: 10px !important;
                font-weight: 600 !important;
                box-shadow: 0 4px 14px rgba(27, 67, 50, 0.22) !important;
            }
            .stButton > button *,
            .stDownloadButton > button *,
            [data-testid="stFormSubmitButton"] button * {
                color: #FFFFFF !important;
            }
            .stButton > button[kind="secondary"],
            .stButton > button[data-testid="stBaseButton-secondary"] {
                background: linear-gradient(135deg, #2D6A4F 0%, #3A7D5E 100%) !important;
                border-color: #2D6A4F !important;
            }

            /* 8. Visible Rounded Pill Tabs */
            [data-baseweb="tab-list"] {
                background: rgba(250, 252, 250, 0.62) !important;
                backdrop-filter: blur(8px);
                padding: 0.4rem 0.5rem !important;
                border-radius: 14px !important;
                border: 1px solid rgba(27, 67, 50, 0.18) !important;
                gap: 0.45rem !important;
            }
            [data-baseweb="tab"] {
                background: rgba(255, 255, 255, 0.88) !important;
                border: 1px solid rgba(27, 67, 50, 0.22) !important;
                border-radius: 10px !important;
                color: #14241C !important;
                font-weight: 700 !important;
                padding: 0.5rem 0.95rem !important;
            }
            [data-baseweb="tab"] *,
            [data-baseweb="tab"] p {
                color: #14241C !important;
                font-weight: 700 !important;
            }
            [data-baseweb="tab"][aria-selected="true"] {
                background: #1B4332 !important;
                border-color: #1B4332 !important;
                color: #FFFFFF !important;
                box-shadow: 0 4px 12px rgba(27, 67, 50, 0.25) !important;
            }
            [data-baseweb="tab"][aria-selected="true"] *,
            [data-baseweb="tab"][aria-selected="true"] p {
                color: #FFFFFF !important;
            }
            [data-baseweb="tab-highlight"] {
                background-color: transparent !important;
                height: 0 !important;
            }

            /* 9. Expanders & Light-Tinted Alerts */
            [data-testid="stExpander"] {
                background: rgba(250, 252, 250, 0.94) !important;
                backdrop-filter: blur(10px);
                border: 1px solid rgba(27, 67, 50, 0.20) !important;
                border-radius: 12px !important;
                box-shadow: 0 6px 18px rgba(20, 36, 28, 0.06);
            }
            [data-testid="stExpander"] summary,
            [data-testid="stExpander"] summary *,
            [data-testid="stExpanderDetails"] * {
                color: #14241C !important;
            }

            [data-testid="stAlert"],
            [data-testid="stAlert"] > div {
                background-color: #E8F3EC !important;
                border: 1px solid rgba(27, 67, 50, 0.24) !important;
                border-radius: 11px !important;
            }
            [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]),
            [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) > div {
                background-color: #E8F3EC !important;
                border-left: 5px solid #2D6A4F !important;
            }
            [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]),
            [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) > div {
                background-color: #D8F3DC !important;
                border-left: 5px solid #1B4332 !important;
            }
            [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]),
            [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) > div {
                background-color: #FEF3C7 !important;
                border-left: 5px solid #D97706 !important;
            }
            [data-testid="stAlert"]:has([data-testid="stAlertContentError"]),
            [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) > div {
                background-color: #FEE2E2 !important;
                border-left: 5px solid #DC2626 !important;
            }
            [data-testid="stAlert"] *,
            [data-testid="stAlert"] p,
            [data-testid="stAlert"] li,
            [data-testid="stAlert"] strong,
            [data-testid="stAlert"] svg {
                color: #14241C !important;
                fill: #14241C !important;
            }

            /* 10. Tables, Forms & Code Blocks */
            [data-testid="stForm"] {
                background: rgba(250, 252, 250, 0.94) !important;
                border: 1px solid rgba(27, 67, 50, 0.20) !important;
                border-radius: 12px !important;
                padding: 1rem 1.15rem !important;
            }
            [data-testid="stTable"] table,
            [data-testid="stTable"] th,
            [data-testid="stTable"] td {
                background: rgba(250, 252, 250, 0.94) !important;
                color: #14241C !important;
                border-color: rgba(27, 67, 50, 0.16) !important;
            }
            [data-testid="stCode"],
            [data-testid="stCode"] pre,
            [data-testid="stCode"] code {
                background: rgba(250, 252, 250, 0.94) !important;
                color: #14241C !important;
                border: 1px solid rgba(27, 67, 50, 0.18) !important;
                border-radius: 12px !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_metric_card(label: str, value: str, subtext: str = "", border_color: str = "#2D6A4F") -> None:
    st.markdown(
        f"""
        <div class="metric-card" style="border-left-color: {border_color};">
            <div class="metric-label">{html.escape(str(label))}</div>
            <div class="metric-value">{html.escape(str(value))}</div>
            <div class="metric-sub">{html.escape(str(subtext))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_advisory_list(items: list[str], empty_msg: str) -> None:
    clean = [item.strip() for item in (items or []) if item and item.strip()]
    if not clean:
        st.info(empty_msg)
        return
    bullets = "".join(f"<li>{html.escape(item)}</li>" for item in clean)
    st.markdown(f'<div class="advisory-box"><ul>{bullets}</ul></div>', unsafe_allow_html=True)


def _image_signature(image: Image.Image, label: str) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return f"{label}:{hashlib.sha256(buf.getvalue()).hexdigest()[:16]}"


def _render_sidebar() -> None:
    """Render a clean farmer-friendly sidebar with zero API key inputs or prompts."""
    with st.sidebar:
        st.markdown("### Severity Scale")
        st.markdown(
            "- **Healthy:** `0% - 5%` infected\n"
            "- **Mild:** `5% - 20%` infected\n"
            "- **Moderate:** `20% - 50%` infected\n"
            "- **Severe:** `> 50%` infected"
        )

        st.divider()
        st.markdown("### Farmer Quick Guide")
        st.markdown(
            "1. Capture or upload a clear photo of **one affected leaf** in daylight.\n"
            "2. Enter your **Field Acres** and **Sprayer Tank Size** for exact tank dosing.\n"
            "3. Ask follow-up questions in **English, Hindi, or Marathi**."
        )

        st.divider()
        st.markdown("### Session Overview")
        history_count = len(st.session_state.get("scan_history", []))
        st.metric("Logged Field Scans", history_count)
        st.caption("**3rd-Year BSc Data Science & AI**\n\nVision AI + NumPy HSV Segmentation + Smart Spray Advisory")


# ---------------------------------------------------------------------------
# Tab Renderers
# ---------------------------------------------------------------------------
def _render_tab_diagnosis(api_key: str) -> None:
    st.session_state.setdefault("uploader_key", 0)
    st.session_state.setdefault("scan_history", [])
    st.session_state.setdefault("qa_history", [])
    st.session_state.setdefault("active_sample", "mild_blight")

    st.markdown('<div class="section-title">Step 1: Select Crop Photo & Field Details</div>', unsafe_allow_html=True)
    input_mode = st.radio(
        "Image Input Source",
        ["Upload Photo", "Live Camera", "Demo Leaf Samples"],
        horizontal=True,
        key="input_mode_radio",
    )

    selected_image: Image.Image | None = None
    image_label = ""

    if input_mode == "Upload Photo":
        uploaded_file = st.file_uploader(
            "Upload a crop or leaf photo (JPG, PNG, WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
            key=f"crop_uploader_{st.session_state['uploader_key']}",
            help="Photograph a single leaf clearly against a plain background for sharpest lesion masking.",
        )
        if uploaded_file is not None:
            try:
                selected_image = Image.open(uploaded_file)
                selected_image.load()
                image_label = uploaded_file.name
            except (UnidentifiedImageError, OSError):
                st.error("Unable to read the uploaded file. Please choose a valid JPG, PNG, or WEBP image.")
                return

    elif input_mode == "Live Camera":
        camera_photo = st.camera_input(
            "Take a live photo of the crop leaf",
            key=f"crop_camera_{st.session_state['uploader_key']}",
            help="Hold your webcam or phone camera steady over a single affected leaf.",
        )
        if camera_photo is not None:
            try:
                selected_image = Image.open(camera_photo)
                selected_image.load()
                image_label = "Live Camera Capture"
            except (UnidentifiedImageError, OSError):
                st.error("Unable to read camera capture. Please retake the photo.")
                return

    else:
        st.markdown("**Choose a built-in Pillow demo leaf (for live project demo):**")
        d1, d2, d3 = st.columns(3)
        with d1:
            if st.button("Healthy Sample (0-5%)", use_container_width=True):
                st.session_state["active_sample"] = "healthy"
        with d2:
            if st.button("Mild Blight Sample (5-20%)", use_container_width=True):
                st.session_state["active_sample"] = "mild_blight"
        with d3:
            if st.button("Severe Rust Sample (>50%)", use_container_width=True):
                st.session_state["active_sample"] = "severe_rust"

        sample_key: SampleKey = st.session_state.get("active_sample", "mild_blight")
        if sample_key not in SAMPLE_OPTIONS:
            sample_key = "mild_blight"
        selected_image = generate_sample_leaf(sample_key)
        image_label = SAMPLE_OPTIONS[sample_key]["label"]
        st.caption(f"Selected Preset: **{image_label}** — {SAMPLE_OPTIONS[sample_key]['caption']}")

    # Context Inputs
    ctx1, ctx2, ctx3, ctx4, ctx5 = st.columns([1.1, 1.15, 1.0, 0.95, 1.0])
    with ctx1:
        growth_stage = st.selectbox("Crop Growth Stage", GROWTH_STAGES, index=1)
    with ctx2:
        weather = st.selectbox("Recent Weather", WEATHER_CONDITIONS, index=1)
    with ctx3:
        output_language = st.selectbox("Output Language", OUTPUT_LANGUAGES, index=0)
    with ctx4:
        field_acres = st.number_input("Field Area (Acres)", min_value=0.1, max_value=500.0, value=1.0, step=0.5)
    with ctx5:
        tank_size_liters = st.number_input("Sprayer Tank (Liters)", min_value=5, max_value=500, value=15, step=5)

    if selected_image is None:
        st.info(
            "Allow camera access above to capture a leaf photo."
            if input_mode == "Live Camera"
            else "Upload a crop leaf photo above, or switch to **Demo Leaf Samples** to test immediately."
        )
        return

    sig = _image_signature(selected_image, image_label)
    if st.session_state.get("last_sig") != sig:
        st.session_state["last_sig"] = sig
        st.session_state["active_analysis"] = None
        st.session_state["qa_history"] = []

    btn_col, hint_col = st.columns([1.4, 2.6])
    with btn_col:
        analyze_clicked = st.button("Analyze Crop Photo", type="primary", use_container_width=True)
    with hint_col:
        st.caption(
            f"Active Image: **{image_label}** ({selected_image.width} x {selected_image.height} px) | "
            f"Field: **{field_acres} Acres**, **{tank_size_liters}L Tank**, **{output_language}**"
        )

    if analyze_clicked:
        if not api_key:
            st.warning("AI Diagnosis service is not configured yet.")
            st.session_state["active_analysis"] = None
            return

        with st.spinner("Validating crop leaf & diagnosing disease..."):
            ai_res = analyze_crop_image(
                image=selected_image,
                api_key=api_key,
                growth_stage=growth_stage,
                weather=weather,
                output_language=output_language,
            )

        if not ai_res["success"]:
            st.error(ai_res["error"])
            st.session_state["active_analysis"] = None
            return

        ai_data = ai_res["data"]
        if not ai_data.get("is_crop_or_leaf", False):
            st.session_state["active_analysis"] = {
                "rejected": True,
                "image_label": image_label,
            }
            st.session_state["qa_history"] = []
        else:
            with st.spinner("Measuring infected leaf area & generating XAI severity heatmap..."):
                severity = assess_leaf_severity_xai(selected_image)
                spread_risk = compute_spread_risk(
                    infected_pct=severity.infected_pct,
                    weather=weather,
                    pathogen_type=ai_data.get("pathogen_type", "None"),
                    growth_stage=growth_stage,
                )

            st.session_state["scan_history"].append(
                {
                    "Scan #": len(st.session_state["scan_history"]) + 1,
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Source": image_label,
                    "Crop": ai_data.get("crop_name", "Unknown"),
                    "Disease": ai_data.get("disease_name", "Unknown"),
                    "Pathogen": ai_data.get("pathogen_type", "None"),
                    "Confidence (%)": ai_data.get("confidence_score", 0),
                    "Severity Level": severity.severity_level,
                    "Infected Area (%)": severity.infected_pct,
                    "Healthy Green (%)": severity.healthy_pct,
                    "Chlorosis (%)": severity.chlorosis_pct,
                    "Necrosis (%)": severity.necrosis_pct,
                    "Growth Stage": growth_stage,
                    "Weather": weather,
                    "Spread Risk": spread_risk.risk_level,
                    "Risk Score": spread_risk.risk_score,
                    "Yield Impact Risk (%)": ai_data.get("yield_loss_risk_pct", 0),
                    "Action Urgency": ai_data.get("action_urgency", "Routine Monitoring"),
                    "Language": output_language,
                }
            )
            st.session_state["active_analysis"] = {
                "rejected": False,
                "ai_data": ai_data,
                "severity": severity,
                "spread_risk": spread_risk,
                "growth_stage": growth_stage,
                "weather": weather,
                "output_language": output_language,
                "image_label": image_label,
            }
            st.session_state["qa_history"] = []

    bundle: dict[str, Any] | None = st.session_state.get("active_analysis")
    if bundle is None:
        p1, p2 = st.columns([1.1, 1.9])
        with p1:
            st.image(selected_image, caption=f"Selected: {image_label}", use_container_width=True)
        with p2:
            st.info(
                "Click **Analyze Crop Photo** to get:\n"
                "- **AI Crop & Disease Check** with root-cause explanation\n"
                "- **Exact Infected Area (%)** and **3-Stage XAI Heatmap**\n"
                "- **Smart Spray Tank Calculator** tailored to your acres & tank size\n"
                "- **Action Plan in English, Hindi, or Marathi** + **AI Agronomist Q&A**"
            )
        return

    if bundle.get("rejected"):
        st.warning("No crop or leaf detected. Please upload a clear photo of a crop, plant, or leaf.")
        st.image(selected_image, caption="Uploaded Image", width=320)
        return

    ai_data: dict[str, Any] = bundle["ai_data"]
    severity: SeverityAnalysis = bundle["severity"]
    spread_risk: SpreadRiskResult = bundle["spread_risk"]

    spray_plan = compute_spray_plan(
        field_acres=float(field_acres),
        tank_size_liters=float(tank_size_liters),
        growth_stage=bundle["growth_stage"],
        dosage_per_liter=float(ai_data.get("dosage_per_liter", 0.0)),
        dosage_unit=ai_data.get("dosage_unit", "ml"),
    )

    # 1. Output Cards & Root Cause
    st.markdown('<div class="section-title">1. Crop Diagnosis, Root Cause & Risk Summary</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    disease_name = ai_data.get("disease_name", "Unknown")
    d_color = "#2D6A4F" if disease_name.strip().lower() == "healthy" else "#C62828"

    with c1:
        _render_metric_card("Crop Name", ai_data.get("crop_name", "Unknown"), "Identified plant")
    with c2:
        _render_metric_card(
            "Disease Name",
            disease_name,
            f"Pathogen: {ai_data.get('pathogen_type', 'None')}",
            border_color=d_color,
        )
    with c3:
        _render_metric_card(
            "Confidence %",
            f"{ai_data.get('confidence_score', 0)}%",
            f"Rating: {ai_data.get('confidence_label', 'Medium')}",
            border_color="#1B4332",
        )
    with c4:
        _render_metric_card(
            "Severity % & Level",
            f"{severity.infected_pct:.1f}% ({severity.severity_level})",
            f"{severity.infected_pixels:,} of {severity.total_leaf_pixels:,} leaf px",
            border_color=severity.severity_color,
        )

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    r1, r2, r3 = st.columns(3)
    yield_risk = int(ai_data.get("yield_loss_risk_pct", 0))
    yield_color = "#2D6A4F" if yield_risk <= 10 else ("#D97706" if yield_risk <= 35 else "#C62828")
    urgency = ai_data.get("action_urgency", "Routine Monitoring")
    urgency_color = "#C62828" if "24-48" in urgency else ("#D97706" if "3-5" in urgency else "#2D6A4F")

    with r1:
        _render_metric_card(
            "Spread Risk",
            spread_risk.risk_level,
            f"Score: {spread_risk.risk_score}/100",
            border_color=spread_risk.risk_color,
        )
    with r2:
        _render_metric_card(
            "Action Urgency",
            urgency,
            "Recommended response window",
            border_color=urgency_color,
        )
    with r3:
        _render_metric_card(
            "Estimated Yield Impact %",
            f"{yield_risk}%",
            "Projected untreated loss",
            border_color=yield_color,
        )

    root_cause_text = (ai_data.get("root_cause_explanation") or "").strip()
    if root_cause_text:
        st.markdown(
            f"""
            <div class="root-cause-card">
                <div class="root-cause-title">Why It Happens (Root Cause)</div>
                <div class="root-cause-body">{html.escape(root_cause_text)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if ai_data.get("visual_symptoms"):
        with st.expander("Observed Visual Symptoms", expanded=False):
            _render_advisory_list(ai_data["visual_symptoms"], "No abnormal symptoms noted.")

    # 2. 3-Stage XAI Visuals & Plotly Charts
    st.markdown('<div class="section-title">2. 3-Stage XAI Visuals & Leaf Severity Breakdown</div>', unsafe_allow_html=True)
    v1, v2, v3 = st.columns(3)
    with v1:
        st.image(severity.original_resized, caption="Original Leaf", use_container_width=True)
    with v2:
        st.image(
            severity.binary_mask_image,
            caption="Lesion Mask (White = Diseased Tissue)",
            use_container_width=True,
        )
    with v3:
        st.image(
            severity.heatmap_overlay_image,
            caption="Severity Heatmap Overlay (Red=Necrosis, Yellow=Chlorosis, Green=Healthy)",
            use_container_width=True,
        )

    g_col, d_col = st.columns(2)
    with g_col:
        st.plotly_chart(
            create_severity_gauge(severity.infected_pct, severity.severity_level),
            use_container_width=True,
            theme=None,
        )
    with d_col:
        st.plotly_chart(
            create_pixel_composition_chart(severity.healthy_pct, severity.chlorosis_pct, severity.necrosis_pct),
            use_container_width=True,
            theme=None,
        )

    # 3. Smart Advisory & Smart Spray Tank Calculator
    st.markdown(
        f'<div class="section-title">3. Smart Advisory & Spray Tank Calculator ({bundle["output_language"]})</div>',
        unsafe_allow_html=True,
    )
    t_imm, t_org, t_chem, t_prev = st.tabs(
        [
            "Immediate Action (Today)",
            "Low-Cost Organic / Home Remedies",
            "Chemical Treatment",
            "Future Prevention",
        ]
    )
    with t_imm:
        _render_advisory_list(ai_data.get("immediate_actions", []), "Continue regular crop monitoring.")
    with t_org:
        _render_advisory_list(ai_data.get("organic_remedies", []), "Maintain soil organic matter and neem care.")
    with t_chem:
        phi_days = int(ai_data.get("pre_harvest_interval_days", 0))
        med_title = ai_data.get("recommended_medicine_name", "No chemical spray required")
        dose_val_chem = float(ai_data.get("dosage_per_liter", 0.0))
        dose_unit_chem = ai_data.get("dosage_unit", "ml")
        st.info(
            f"**Generic Medicine:** {med_title} | "
            f"**Dosage:** {f'{dose_val_chem:.1f} {dose_unit_chem}/L' if dose_val_chem > 0 else 'No chemical spray needed'}"
        )
        safety_msg = ai_data.get("chemical_safety_warning", "")
        if phi_days > 0 or safety_msg:
            st.warning(
                f"**Harvest Safety Warning (PHI: {phi_days} days):** {safety_msg}"
                if phi_days > 0
                else f"**Harvest Safety Warning:** {safety_msg}"
            )
        _render_advisory_list(ai_data.get("chemical_treatments", []), "No chemical spray needed.")
    with t_prev:
        _render_advisory_list(ai_data.get("prevention_tips", []), "Practice crop rotation and proper spacing.")

    st.markdown(
        f'<div class="section-title">Smart Spray Tank Calculator ({field_acres} Acres | {tank_size_liters}L Tank)</div>',
        unsafe_allow_html=True,
    )
    dose_val = float(spray_plan["dosage_per_liter"])
    dose_unit = spray_plan["dosage_unit"]
    med_name = ai_data.get("recommended_medicine_name", "No chemical spray required")

    sc1, sc2, sc3, sc4 = st.columns(4)
    with sc1:
        _render_metric_card(
            "Generic Medicine",
            med_name,
            f"Rate: {dose_val:.1f} {dose_unit} / Liter" if dose_val > 0 else "No chemical needed",
        )
    with sc2:
        _render_metric_card(
            "Total Water Needed",
            f"{spray_plan['total_water_l']:.0f} Liters",
            f"~{spray_plan['water_per_acre']:.0f} L/acre ({bundle['growth_stage']})",
            border_color="#1B4332",
        )
    with sc3:
        _render_metric_card(
            "Sprayer Tanks Needed",
            f"{spray_plan['whole_tanks']} Tanks",
            f"{spray_plan['exact_tanks']:.1f} x {tank_size_liters}L tank"
            + (f" ({spray_plan['dose_per_tank']:.1f} {dose_unit}/tank)" if dose_val > 0 else ""),
            border_color="#8C6239",
        )
    with sc4:
        _render_metric_card(
            "Total Medicine Needed",
            spray_plan["total_med_display"] if dose_val > 0 else "0 ml / 0 g",
            f"For {field_acres} acres total",
            border_color="#D97706" if dose_val > 0 else "#2D6A4F",
        )

    # 4. Ask the AI Agronomist
    st.markdown('<div class="section-title">4. Ask the AI Agronomist</div>', unsafe_allow_html=True)
    with st.form(key="agronomist_qa_form", clear_on_submit=True):
        qa_col1, qa_col2 = st.columns([3.2, 1.0])
        with qa_col1:
            user_question = st.text_input(
                f"Ask any question about this {ai_data.get('crop_name', 'crop')} diagnosis (replies in {bundle['output_language']})",
                placeholder="e.g., Can I spray before rain? Is it safe for bees during flowering?",
            )
        with qa_col2:
            st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
            ask_submitted = st.form_submit_button("Ask Agronomist", use_container_width=True)

    if ask_submitted and user_question.strip():
        with st.spinner("Asking AI Agronomist..."):
            ok, reply = ask_ai_agronomist(
                question=user_question,
                api_key=api_key,
                diagnosis=ai_data,
                severity=severity,
                spread_risk=spread_risk,
                growth_stage=bundle["growth_stage"],
                weather=bundle["weather"],
                output_language=bundle["output_language"],
            )
        if ok:
            st.session_state["qa_history"].append({"question": user_question.strip(), "answer": reply})
        else:
            st.error(reply)

    for item in reversed(st.session_state.get("qa_history", [])):
        st.markdown(
            f"""
            <div class="qa-card">
                <div class="qa-question">Q: {html.escape(item['question'])}</div>
                <div class="qa-answer">{html.escape(item['answer'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    bundle["spray_plan"] = spray_plan
    bundle["field_acres"] = float(field_acres)
    bundle["tank_size_liters"] = float(tank_size_liters)


def _render_tab_history() -> None:
    st.markdown('<div class="section-title">Field History & Session Analytics</div>', unsafe_allow_html=True)
    history: list[dict[str, Any]] = st.session_state.get("scan_history", [])

    if not history:
        st.info(
            "No crop scans have been logged yet in this session. Analyze a valid crop leaf in "
            "**Tab 1 — Disease Diagnosis & Severity** to view field analytics and download CSV records."
        )
        return

    df = pd.DataFrame(history)

    total_scans = len(df)
    avg_severity = float(df["Infected Area (%)"].mean())
    non_none_pathogens = df[df["Pathogen"] != "None"]["Pathogen"]
    common_pathogen = (
        non_none_pathogens.mode().iloc[0] if not non_none_pathogens.empty else "None (All Healthy)"
    )
    high_risk_count = int(df["Spread Risk"].isin(["High", "Critical"]).sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _render_metric_card("Total Scans", str(total_scans), "Valid crop scans logged")
    with k2:
        _render_metric_card("Avg Severity %", f"{avg_severity:.1f}%", "Mean infected leaf area", border_color="#E65100")
    with k3:
        _render_metric_card("Most Common Pathogen", str(common_pathogen), "Top causal agent", border_color="#8C6239")
    with k4:
        _render_metric_card("High/Critical Alerts", str(high_risk_count), "Scans needing fast action", border_color="#C62828")

    st.markdown("<br>", unsafe_allow_html=True)
    c_left, c_right = st.columns([1.4, 1.0])
    trend_fig, dist_fig = create_history_analytics_charts(df)
    with c_left:
        st.plotly_chart(trend_fig, use_container_width=True, theme=None)
    with c_right:
        st.plotly_chart(dist_fig, use_container_width=True, theme=None)

    st.markdown('<div class="section-title">Logged Scan Records</div>', unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, hide_index=True)

    btn1, btn2, _ = st.columns([1.3, 1.0, 1.7])
    with btn1:
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Scan History (CSV)",
            data=csv_bytes,
            file_name=f"field_scan_history_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
        )
    with btn2:
        if st.button("Clear Session History", use_container_width=True):
            st.session_state["scan_history"] = []
            st.rerun()


def _render_tab_pdf_report() -> None:
    st.markdown('<div class="section-title">Exportable Clinical & Spray PDF Report</div>', unsafe_allow_html=True)
    bundle: dict[str, Any] | None = st.session_state.get("active_analysis")

    if bundle is None or bundle.get("rejected"):
        st.info(
            "Analyze a valid crop leaf photo in **Tab 1 — Disease Diagnosis & Severity** "
            "to generate your downloadable PDF report with embedded XAI images and spray dosage plan."
        )
        return

    ai_data: dict[str, Any] = bundle["ai_data"]
    severity: SeverityAnalysis = bundle["severity"]
    spread_risk: SpreadRiskResult = bundle["spread_risk"]
    spray_plan = bundle.get("spray_plan") or compute_spray_plan(
        field_acres=1.0,
        tank_size_liters=15.0,
        growth_stage=bundle["growth_stage"],
        dosage_per_liter=float(ai_data.get("dosage_per_liter", 0.0)),
        dosage_unit=ai_data.get("dosage_unit", "ml"),
    )
    field_acres = float(bundle.get("field_acres", 1.0))
    tank_size_liters = float(bundle.get("tank_size_liters", 15.0))

    st.write(
        "Your formatted A4 report includes the crop diagnosis, root cause, severity %, spread risk, "
        "field spray dosage plan, treatment recommendations, and **embedded Original + Heatmap Overlay images**."
    )

    p1, p2 = st.columns([1.2, 1.8])
    with p1:
        st.image(severity.heatmap_overlay_image, caption="Embedded in PDF: Severity Heatmap Overlay", use_container_width=True)
    with p2:
        _render_metric_card(
            "Report Ready",
            f"{ai_data.get('crop_name', 'Crop')} — {ai_data.get('disease_name', 'Diagnosis')}",
            f"Severity: {severity.severity_level} ({severity.infected_pct:.1f}%) | Tank Plan: {spray_plan['whole_tanks']} x {tank_size_liters:.0f}L",
        )
        st.markdown("<br>", unsafe_allow_html=True)
        pdf_bytes = generate_pdf_report(
            diagnosis=ai_data,
            severity=severity,
            spread_risk=spread_risk,
            spray_plan=spray_plan,
            growth_stage=bundle["growth_stage"],
            weather=bundle["weather"],
            field_acres=field_acres,
            tank_size_liters=tank_size_liters,
            output_language=bundle["output_language"],
        )
        slug = (ai_data.get("crop_name") or "crop").lower().replace(" ", "_")
        st.download_button(
            label="Download Diagnosis Report (PDF)",
            data=pdf_bytes,
            file_name=f"{slug}_crop_advisory_report.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )


def _render_tab_methodology() -> None:
    st.markdown('<div class="section-title">Architecture & Methodology (BSc Data Science & AI Viva)</div>', unsafe_allow_html=True)

    # 1. Problem Statement
    st.markdown(
        """
        <div class="method-card">
            <h4>1. Problem Statement</h4>
            <p>
                Crop diseases cause substantial annual yield losses for smallholder farmers due to delayed visual identification,
                misuse of chemical pesticides without dosage guidance, and lack of quantitative severity tracking. Traditional
                deep-learning classifiers often act as black-box predictors restricted to a fixed set of laboratory classes (e.g., PlantVillage),
                failing on unseen crops, non-leaf images, or real-world field advisory needs. This project addresses these gaps by
                combining <b>multimodal Vision AI</b> with <b>deterministic HSV computer vision</b> to deliver accurate any-crop disease
                detection, quantitative lesion severity scoring, context-aware risk analysis, and actionable spray calculations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. System Architecture & Workflow Diagram
    st.markdown('<div class="section-title">2. System Architecture &amp; Workflow Diagram</div>', unsafe_allow_html=True)
    st.code(
        "Farmer Input (Upload Photo / Live Camera / Demo Leaf Sample)\n"
        "   + Context (Growth Stage, Weather, Field Acres, Tank Size, Output Language)\n"
        "  │\n"
        "  ▼\n"
        "[Stage 1: AI-First Gate & Pathology — Google GenAI SDK]\n"
        "  ├─ Normalize EXIF + RGB + Resize (<=1024x1024) + JPEG Byte Encoding\n"
        "  ├─ Primary Model: gemini-3.8-flash  ──(on error)──> Fallback: gemini-3.5-flash-lite\n"
        "  ├─ Strict Check: is_crop_or_leaf == False  ──> HALT (Warn user; skip CV & logging)\n"
        "  └─ Valid Crop  ──> Crop, Disease, Pathogen, Root Cause, Yield Impact %, Medicine & g/L or ml/L Dosage\n"
        "  │\n"
        "  ▼\n"
        "[Stage 2: Deterministic Computer Vision — Pillow + NumPy HSV Segmentation]\n"
        "  ├─ Resize <=512x512 -> Vectorized RGB-to-HSV Transform\n"
        "  ├─ Background Rejection: Exclude neutral walls/shadows (S < 0.16, V < 0.06) & sky (170°-335°)\n"
        "  ├─ Pixel Masks: Healthy Green (66°-166°) | Chlorosis (34°-66°) | Necrosis (<34°, >335°, leaf-core spots)\n"
        "  ├─ Severity % = (Diseased Leaf Pixels / max(Total Leaf Pixels, 1)) * 100\n"
        "  └─ 3-Stage XAI Visuals: Original Leaf | Binary Lesion Mask | Red/Yellow/Green Heatmap Overlay\n"
        "  │\n"
        "  ▼\n"
        "[Stage 3: Precision Agronomy Decision Support & Export]\n"
        "  ├─ Spread Risk Heuristic (Severity % + Weather x Pathogen Matrix + Growth Stage)\n"
        "  ├─ Smart Spray Tank Calculator (Water/Acre x Acres -> Tank Count & Total Medicine)\n"
        "  ├─ Multilingual Smart Advisory (English / Hindi / Marathi) + AI Agronomist Follow-up Q&A\n"
        "  └─ Field History Analytics (Pandas + Plotly + CSV) & Latin-1 Safe fpdf2 PDF Report",
        language="text",
    )

    # 3 & 4. HSV Math + Hybrid AI/CV Justification
    col_math, col_just = st.columns(2)
    with col_math:
        st.markdown(
            """
            <div class="method-card">
                <h4>3. HSV Color-Space Segmentation Formula</h4>
                <p>RGB values are normalized to <code>[0, 1]</code>, with <code>Cmax = max(R, G, B)</code>, <code>Cmin = min(R, G, B)</code>, and <code>Delta = Cmax - Cmin</code>:</p>
                <ul>
                    <li><b>Hue (H):</b> <code>60 * (((G-B)/Delta) mod 6)</code> if <code>Cmax=R</code>; <code>60 * (((B-R)/Delta) + 2)</code> if <code>Cmax=G</code>; <code>60 * (((R-G)/Delta) + 4)</code> if <code>Cmax=B</code>.</li>
                    <li><b>Saturation (S):</b> <code>Delta / Cmax</code> (0 if <code>Cmax=0</code>); <b>Value (V):</b> <code>Cmax</code>.</li>
                    <li><b>Background Filter:</b> Rejects neutral pixels (<code>S &lt; 0.16</code> or <code>V &lt; 0.06</code>) and sky/blue hues (<code>170&deg; &le; H &le; 335&deg;</code>).</li>
                    <li><b>Severity Formula:</b> <code>Infected % = ((Chlorosis + Necrosis) / max(Total Leaf Pixels, 1)) * 100</code>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_just:
        st.markdown(
            """
            <div class="method-card">
                <h4>4. Hybrid AI + Computer Vision Justification</h4>
                <p>Using either Vision AI or Classical CV alone is insufficient for real-world precision agriculture:</p>
                <ul>
                    <li><b>Why Vision AI Alone Is Not Enough:</b> LLMs excel at semantic species/disease recognition and localized agronomy reasoning across any crop, but cannot deterministically count exact pixel-level lesion area percentages.</li>
                    <li><b>Why HSV CV Alone Is Not Enough:</b> Color thresholding measures exact chlorotic/necrotic surface ratios transparently, but cannot distinguish visually similar fungal vs. bacterial diseases or validate whether an image is actually a leaf.</li>
                    <li><b>Combined Advantage:</b> Gemini performs semantic validation, pathology, and dosage reasoning first; NumPy HSV segmentation then provides explainable, reproducible XAI masks and severity metrics.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 5. Tech Stack
    st.markdown('<div class="section-title">5. Cloud-Safe Tech Stack</div>', unsafe_allow_html=True)
    st.table(
        pd.DataFrame(
            [
                {"Layer": "Web UI & Camera", "Technology": "streamlit >= 1.38.0", "Purpose": "4-tab responsive dashboard, live camera, uploader, silent secrets"},
                {"Layer": "Multimodal AI", "Technology": "google-genai (gemini-3.8-flash / 3.5-flash-lite)", "Purpose": "JPEG Vision validation, structured JSON diagnosis, multilingual Q&A"},
                {"Layer": "Computer Vision (XAI)", "Technology": "pillow + numpy (OpenCV-free)", "Purpose": "Vectorized RGB-to-HSV segmentation, binary lesion mask, heatmap overlay"},
                {"Layer": "Charts & Analytics", "Technology": "plotly + pandas", "Purpose": "Severity gauge, pixel composition donut, session history & CSV export"},
                {"Layer": "PDF Export", "Technology": "fpdf2 + tempfile", "Purpose": "Latin-1 sanitized A4 clinical & spray dosage report with embedded visuals"},
            ]
        )
    )

    # 6 & 7. Limitations & Future Scope
    col_lim, col_fut = st.columns(2)
    with col_lim:
        st.markdown(
            """
            <div class="method-card">
                <h4>6. Current Limitations</h4>
                <ul>
                    <li><b>Lighting & Shadow Sensitivity:</b> Harsh glare or deep shadows on field leaves can shift HSV Value/Saturation thresholds slightly.</li>
                    <li><b>Single-Leaf Framing:</b> Quantitative severity % is most accurate when a single leaf fills the center rather than dense overlapping canopies.</li>
                    <li><b>Internet Requirement for LLM:</b> Semantic AI diagnosis and multilingual Q&amp;A require active connectivity to Google Gemini APIs.</li>
                    <li><b>Heuristic Spray Volume:</b> Water volume per acre uses standard growth-stage baselines rather than crop-specific canopy height measurements.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_fut:
        st.markdown(
            """
            <div class="method-card">
                <h4>7. Future Scope</h4>
                <ul>
                    <li><b>Offline Edge Deployment:</b> Pair a lightweight quantized MobileNet/ONNX model on-device for zero-connectivity rural regions.</li>
                    <li><b>UAV / Drone Plot Mapping:</b> Extend HSV lesion indexing to orthomosaic field imagery for whole-farm heatmaps and variable-rate spraying.</li>
                    <li><b>IoT Weather &amp; Soil Fusion:</b> Stream live field humidity, leaf-wetness, and soil NPK sensors into the Spread Risk engine.</li>
                    <li><b>Regional Outbreak Alerts:</b> Aggregate anonymized GPS-tagged diagnoses to warn nearby farmers of emerging blight or rust waves.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    _inject_custom_css()
    api_key = get_silent_api_key()
    _render_sidebar()

    st.markdown(
        """
        <div class="hero-banner">
            <h1>AI-Based Crop Disease Detection, Severity Assessment & Smart Advisory System</h1>
            <p>Upload a leaf photo, use your live camera, or test demo samples for instant AI disease detection, HSV lesion severity measurement, smart spray tank dosing, and multilingual agronomy guidance.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Disease Diagnosis & Severity",
            "2. Field History & Analytics",
            "3. Exportable PDF Report",
            "4. Architecture & Methodology",
        ]
    )

    with tab1:
        _render_tab_diagnosis(api_key)
    with tab2:
        _render_tab_history()
    with tab3:
        _render_tab_pdf_report()
    with tab4:
        _render_tab_methodology()


if __name__ == "__main__":
    main()
