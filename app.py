"""AI-Based Crop Disease Detection, Severity Assessment & Smart Advisory System.

Single-file, production-ready Streamlit application featuring:
  1. 3-Stage XAI Computer Vision Pipeline (Pillow + NumPy HSV segmentation):
     Original Image | Binary Lesion Mask | Red/Yellow/Green Severity Heatmap Overlay
  2. Context-Aware Disease Spread Risk Engine (Growth Stage + Weather + Pathogen + Severity)
  3. Google Gemini 2.5 Flash Vision with strict Pydantic JSON Schema & Multilingual Advisory
  4. 4-Tab Dashboard: Diagnosis & Severity | Field History & Analytics (CSV) |
     Exportable PDF Report (with embedded images) | Architecture & Methodology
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
from typing import Any, Literal
import unicodedata

from dotenv import load_dotenv
from fpdf import FPDF
from google import genai
from google.genai import types
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, UnidentifiedImageError
import plotly.graph_objects as go
from pydantic import BaseModel, Field
import streamlit as st

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
load_dotenv()

MODEL_NAME = "gemini-2.5-flash"
MAX_API_IMAGE_SIDE = 1024
MAX_CV_ANALYSIS_SIDE = 512

GROWTH_STAGES = ["Seedling", "Vegetative", "Flowering", "Fruiting"]
WEATHER_CONDITIONS = ["Dry & Sunny", "Warm & Humid", "Heavy Rain/Wet", "Cool & Damp"]
OUTPUT_LANGUAGES = ["English", "Hindi", "Marathi"]

SampleKey = Literal["healthy", "moderate_blight", "severe_rust"]

SAMPLE_OPTIONS: dict[str, dict[str, str]] = {
    "healthy": {
        "label": "Healthy Crop Leaf",
        "caption": "Clean chlorophyll foliage (0-5% Healthy)",
    },
    "moderate_blight": {
        "label": "Early Blight Leaf",
        "caption": "Concentric brown necrotic rings & yellow halos (Moderate 20-50%)",
    },
    "severe_rust": {
        "label": "Severe Leaf Rust",
        "caption": "Widespread chlorosis & rust pustules (Severe >50%)",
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
    page_title="CropCare AI | XAI Disease Detection & Smart Advisory",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Data Models (AI Vision Schema & CV Severity Results)
# ---------------------------------------------------------------------------
class EnglishAdvisoryFallback(BaseModel):
    """Concise English mirror used for Latin-1 PDF export when UI language is Hindi/Marathi."""

    immediate_actions: list[str] = Field(default_factory=list)
    organic_remedies: list[str] = Field(default_factory=list)
    chemical_treatments: list[str] = Field(default_factory=list)
    chemical_safety_warning: str = Field(default="")
    prevention_tips: list[str] = Field(default_factory=list)


class CropDiagnosisResult(BaseModel):
    """Structured JSON schema returned by Gemini 2.5 Flash Vision."""

    is_plant_or_crop: bool = Field(
        description=(
            "True if the image depicts a plant, crop, leaf, stem, fruit, or botanical foliage "
            "sample. False if it shows people, vehicles, screenshots, animals, or non-plant objects."
        )
    )
    rejection_reason: str = Field(
        default="",
        description="Polite one-sentence reason if is_plant_or_crop is False; otherwise empty string.",
    )
    crop_name: str = Field(
        default="Unknown Crop",
        description="Crop or plant species in English (e.g., Tomato, Potato, Wheat, Rice).",
    )
    disease_name: str = Field(
        default="Unknown",
        description="Disease or condition name in English, or 'Healthy' if no disease is present.",
    )
    pathogen_type: Literal[
        "Fungal",
        "Bacterial",
        "Viral",
        "Pest",
        "Nutrient Deficiency",
        "None",
    ] = Field(
        default="None",
        description="Causal category. Use 'None' if the plant is healthy.",
    )
    confidence_score: int = Field(default=0, ge=0, le=100)
    confidence_label: Literal["High", "Medium", "Low"] = Field(default="Medium")
    yield_loss_risk_pct: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Estimated crop yield loss risk percentage (0 to 100) if left untreated.",
    )
    action_urgency: Literal[
        "Immediate - within 24h",
        "Moderate - within 3-5 days",
        "Routine Monitoring",
    ] = Field(
        default="Routine Monitoring",
        description="Recommended intervention urgency window based on severity, growth stage, and weather.",
    )
    visual_symptoms: list[str] = Field(
        default_factory=list,
        description="2 to 4 concise visual symptoms observed on the leaf (in requested output language).",
    )
    immediate_actions: list[str] = Field(
        default_factory=list,
        description="3 to 5 context-aware immediate steps (in requested output language).",
    )
    organic_remedies: list[str] = Field(
        default_factory=list,
        description="3 to 5 organic/eco-friendly remedies (in requested output language).",
    )
    chemical_treatments: list[str] = Field(
        default_factory=list,
        description="3 to 5 chemical treatment options with active ingredients (in requested output language).",
    )
    chemical_safety_warning: str = Field(
        default=(
            "Always wear protective gloves and a mask, follow label dosage instructions, "
            "and observe pre-harvest intervals."
        ),
        description="Safety warning in requested output language.",
    )
    prevention_tips: list[str] = Field(
        default_factory=list,
        description="3 to 5 preventive practices tailored to growth stage & weather (in requested output language).",
    )
    english_advisory_for_pdf: EnglishAdvisoryFallback = Field(
        default_factory=EnglishAdvisoryFallback,
        description=(
            "When requested output language is Hindi or Marathi, populate concise English equivalents "
            "of the 5 advisory fields above for clean Latin-1 PDF report export. Leave empty for English."
        ),
    )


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
# Stage 1: Computer Vision & Explainable AI (Pillow + NumPy, OpenCV-Free)
# ---------------------------------------------------------------------------
def rgb_to_hsv_numpy(rgb_array: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB (uint8 HxWx3) to HSV conversion in pure NumPy.

    Returns:
      h: Hue in [0, 360) degrees
      s: Saturation in [0, 1]
      v: Value in [0, 1]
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


def _compute_interior_envelope(seed_mask: np.ndarray) -> np.ndarray:
    """Fill interior holes inside the leaf silhouette via 4-way scanline projection."""
    from_left = np.maximum.accumulate(seed_mask, axis=1)
    from_right = np.maximum.accumulate(seed_mask[:, ::-1], axis=1)[:, ::-1]
    from_top = np.maximum.accumulate(seed_mask, axis=0)
    from_bottom = np.maximum.accumulate(seed_mask[::-1, :], axis=0)[::-1, :]
    return (from_left & from_right) & (from_top & from_bottom)


def _compute_mask_boundary(mask: np.ndarray) -> np.ndarray:
    """Extract a crisp 1-pixel contour around a boolean mask using NumPy shifts."""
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
        return "Healthy", "#2E7D32"
    if infected_pct <= 20.0:
        return "Mild", "#D9A404"
    if infected_pct <= 50.0:
        return "Moderate", "#E65100"
    return "Severe", "#C62828"


def assess_leaf_severity_xai(image: Image.Image) -> SeverityAnalysis:
    """Run 3-stage HSV color-space segmentation and generate XAI visual outputs.

    Stages produced:
      1. Original Leaf/Crop Image (resized consistently for comparison)
      2. Binary Lesion Mask (White = diseased tissue, Black = healthy/background)
      3. Severity Heatmap Overlay (semi-transparent Red/Yellow/Green infection hotspots)
    """
    rgb_img = image.convert("RGB")
    width, height = rgb_img.size
    max_dim = max(width, height)
    if max_dim > MAX_CV_ANALYSIS_SIDE:
        scale = MAX_CV_ANALYSIS_SIDE / float(max_dim)
        rgb_img = rgb_img.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.BILINEAR,
        )

    rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
    h, s, v = rgb_to_hsv_numpy(rgb_arr)

    # 1) Healthy chlorophyll green (66 deg - 165 deg)
    healthy_mask = (h >= 66.0) & (h <= 165.0) & (s >= 0.16) & (v >= 0.12)

    # 2) Chlorosis / yellowing / early stress (34 deg - 66 deg)
    chlorosis_mask = (h >= 34.0) & (h < 66.0) & (s >= 0.15) & (v >= 0.14)

    # 3) Necrosis / rust / brown blight (< 34 deg or >= 338 deg, plus enclosed dark/mildew spots)
    chromatic_necrosis = (((h >= 0.0) & (h < 34.0)) | (h >= 338.0)) & (s >= 0.15) & (v >= 0.08)

    plant_seed = healthy_mask | chlorosis_mask | chromatic_necrosis
    interior_mask = _compute_interior_envelope(plant_seed)

    dark_necrotic = interior_mask & (v >= 0.04) & (v < 0.26) & (s >= 0.06)
    pale_mildew = interior_mask & (v >= 0.62) & (v <= 0.88) & (s >= 0.08) & (s < 0.16)

    necrosis_mask = chromatic_necrosis | dark_necrotic | pale_mildew
    # Enforce strictly disjoint masks so pixel percentages sum cleanly to 100%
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
        chlorosis_pct = round((chlorosis_pixels / total_leaf_pixels) * 100.0, 2)
        necrosis_pct = round((necrosis_pixels / total_leaf_pixels) * 100.0, 2)
        infected_pct = round(chlorosis_pct + necrosis_pct, 2)
        healthy_pct = round(max(0.0, 100.0 - infected_pct), 2)
    else:
        chlorosis_pct = 0.0
        necrosis_pct = 0.0
        infected_pct = 0.0
        healthy_pct = 0.0

    severity_level, severity_color = classify_severity(infected_pct)

    # Visual 2: Binary Lesion Mask (White = Diseased Tissue, Deep Charcoal = Healthy/BG)
    binary_arr = np.full_like(rgb_arr, fill_value=14, dtype=np.uint8)
    binary_arr[healthy_mask] = np.array([34, 52, 38], dtype=np.uint8)  # subtle leaf silhouette
    binary_arr[infected_mask] = np.array([255, 255, 255], dtype=np.uint8)
    binary_mask_image = Image.fromarray(binary_arr, mode="RGB")

    # Visual 3: Semi-transparent Red / Yellow / Green Severity Heatmap Overlay
    base_float = rgb_arr.astype(np.float32)
    heatmap = np.zeros_like(base_float)

    bg_mask = ~leaf_mask
    gray_bg = np.mean(base_float, axis=-1, keepdims=True) * 0.42 + 88.0
    heatmap[bg_mask] = np.repeat(gray_bg, 3, axis=-1)[bg_mask]

    # Healthy = semi-transparent emerald green
    green_tint = np.array([46.0, 160.0, 67.0], dtype=np.float32)
    heatmap[healthy_mask] = base_float[healthy_mask] * 0.65 + green_tint * 0.35

    # Chlorosis = semi-transparent amber-yellow hotspot
    yellow_tint = np.array([251.0, 192.0, 45.0], dtype=np.float32)
    heatmap[chlorosis_mask] = base_float[chlorosis_mask] * 0.42 + yellow_tint * 0.58

    # Necrosis / Severe Lesions = semi-transparent crimson-red hotspot
    red_tint = np.array([229.0, 48.0, 48.0], dtype=np.float32)
    heatmap[necrosis_mask] = base_float[necrosis_mask] * 0.32 + red_tint * 0.68

    # Crisp boundary around infection hotspots for XAI clarity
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
# Stage 2: Context-Aware Disease Spread Risk Scoring
# ---------------------------------------------------------------------------
def compute_spread_risk(
    infected_pct: float,
    weather: str,
    pathogen_type: str,
    growth_stage: str,
) -> SpreadRiskResult:
    """Compute a transparent Disease Spread Risk Score (Low / Moderate / High / Critical)."""
    if pathogen_type == "None" and infected_pct <= 5.0:
        return SpreadRiskResult(
            risk_level="Low",
            risk_score=8,
            risk_color="#2E7D32",
            rationale="Foliage is healthy with minimal discoloration; routine monitoring advised.",
        )

    # 1. Base Severity Component (0 - 50 pts)
    severity_pts = min(50.0, infected_pct * 0.72)

    # 2. Weather x Pathogen Interaction Component (0 - 35 pts)
    weather_matrix: dict[str, dict[str, int]] = {
        "Fungal": {"Heavy Rain/Wet": 34, "Warm & Humid": 28, "Cool & Damp": 20, "Dry & Sunny": 6},
        "Bacterial": {"Heavy Rain/Wet": 35, "Warm & Humid": 26, "Cool & Damp": 15, "Dry & Sunny": 7},
        "Viral": {"Dry & Sunny": 25, "Warm & Humid": 20, "Cool & Damp": 10, "Heavy Rain/Wet": 8},
        "Pest": {"Dry & Sunny": 26, "Warm & Humid": 24, "Cool & Damp": 10, "Heavy Rain/Wet": 8},
        "Nutrient Deficiency": {"Heavy Rain/Wet": 12, "Warm & Humid": 8, "Cool & Damp": 8, "Dry & Sunny": 6},
        "None": {"Heavy Rain/Wet": 12, "Warm & Humid": 10, "Cool & Damp": 8, "Dry & Sunny": 4},
    }
    env_pts = weather_matrix.get(pathogen_type, weather_matrix["Fungal"]).get(weather, 12)

    # 3. Growth Stage Vulnerability Component (0 - 15 pts)
    stage_pts_map = {
        "Seedling": 14,
        "Flowering": 11,
        "Fruiting": 8,
        "Vegetative": 6,
    }
    stage_pts = stage_pts_map.get(growth_stage, 6)

    score = int(round(min(100.0, max(5.0, severity_pts + env_pts + stage_pts))))

    if score >= 75:
        level, color = "Critical", "#B71C1C"
    elif score >= 50:
        level, color = "High", "#E65100"
    elif score >= 25:
        level, color = "Moderate", "#D9A404"
    else:
        level, color = "Low", "#2E7D32"

    rationale = (
        f"Driven by {infected_pct:.1f}% infected leaf area, {pathogen_type.lower()} pathogen dynamics "
        f"under '{weather}' weather, and {growth_stage.lower()} crop vulnerability."
    )
    return SpreadRiskResult(risk_level=level, risk_score=score, risk_color=color, rationale=rationale)


# ---------------------------------------------------------------------------
# Stage 3: Google Gemini Vision AI Analyzer
# ---------------------------------------------------------------------------
def resolve_gemini_api_key(st_secrets: Any, sidebar_key: str = "") -> tuple[str, str]:
    """Resolve GEMINI_API_KEY via Sidebar -> st.secrets -> Environment/.env."""
    if sidebar_key and sidebar_key.strip():
        return sidebar_key.strip(), "Sidebar Input"

    try:
        if st_secrets is not None and "GEMINI_API_KEY" in st_secrets:
            secret_val = str(st_secrets["GEMINI_API_KEY"]).strip()
            if secret_val and secret_val != "your-google-gemini-api-key-here":
                return secret_val, "Streamlit Secrets"
    except Exception:  # noqa: BLE001
        pass

    env_val = os.getenv("GEMINI_API_KEY", "").strip()
    if env_val and env_val != "your-google-gemini-api-key-here":
        return env_val, "Environment / .env"

    return "", "Not Configured"


def _prepare_api_image(image: Image.Image) -> Image.Image:
    """Convert image to RGB and resize smoothly for fast Gemini Vision inference."""
    rgb_image = image.convert("RGB")
    width, height = rgb_image.size
    max_dim = max(width, height)
    if max_dim > MAX_API_IMAGE_SIDE:
        scale = MAX_API_IMAGE_SIDE / float(max_dim)
        rgb_image = rgb_image.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.LANCZOS,
        )
    return rgb_image


def _build_gemini_prompt(
    growth_stage: str,
    weather: str,
    output_language: str,
    severity_pct: float,
    severity_level: str,
) -> str:
    """Construct a context-aware agricultural pathology prompt."""
    bilingual_rule = (
        "Since Output Language is English, leave english_advisory_for_pdf lists empty."
        if output_language == "English"
        else (
            f"IMPORTANT: Write visual_symptoms, immediate_actions, organic_remedies, "
            f"chemical_treatments, chemical_safety_warning, and prevention_tips in natural {output_language} "
            f"(Devanagari script). ALSO populate english_advisory_for_pdf with concise English translations "
            f"of immediate_actions, organic_remedies, chemical_treatments, chemical_safety_warning, and prevention_tips "
            f"so the downloadable PDF report remains readable."
        )
    )
    return (
        "You are an expert agricultural plant pathologist and precision agronomy advisor.\n\n"
        "STEP 1 — Plant / Crop Validation:\n"
        "Determine if this image depicts a plant, crop, leaf, stem, fruit, or botanical foliage sample "
        "(isolated studio leaves or botanical leaf samples count as True). If it is NOT a plant/crop image "
        "(e.g., selfie, vehicle, screenshot, animal, household item), set is_plant_or_crop=false and write a "
        "polite rejection_reason asking for a crop or leaf photo.\n\n"
        "STEP 2 — Context-Aware Diagnosis & Advisory (when is_plant_or_crop=true):\n"
        f"- Field Context: Crop Growth Stage = {growth_stage}; Recent Weather = {weather}.\n"
        f"- Quantitative CV Estimate: ~{severity_pct:.1f}% discolored/infected area ({severity_level}).\n"
        "- Identify crop_name and disease_name (or 'Healthy') in English.\n"
        "- Classify pathogen_type strictly as: Fungal, Bacterial, Viral, Pest, Nutrient Deficiency, or None.\n"
        "- Estimate yield_loss_risk_pct (0 to 100) if untreated and action_urgency strictly as one of: "
        "'Immediate - within 24h', 'Moderate - within 3-5 days', or 'Routine Monitoring'.\n"
        "- Tailor immediate_actions, organic_remedies, chemical_treatments (with active ingredients & precautions), "
        "chemical_safety_warning, and prevention_tips specifically to the growth stage and weather conditions.\n"
        f"- {bilingual_rule}\n"
        "- Do NOT include emojis in any field."
    )


def _classify_api_error(exc: Exception) -> str:
    """Map raw SDK/network errors to clear, beginner-friendly messages."""
    msg = str(exc)
    lower = msg.lower()
    if "api_key_invalid" in lower or "api key not valid" in lower or "401" in lower or "403" in lower:
        return (
            "Your Gemini API key appears invalid or lacks permission. "
            "Please verify the key in the sidebar or Streamlit Secrets."
        )
    if "429" in lower or "quota" in lower or "resource_exhausted" in lower or "rate limit" in lower:
        return (
            "The Gemini API rate limit or free-tier quota was reached. "
            "Please wait a moment and try again."
        )
    if "timeout" in lower or "connection" in lower or "network" in lower or "dns" in lower:
        return (
            "Network timeout while reaching Google Gemini Vision. "
            "Please check your internet connection and retry."
        )
    return f"AI analysis could not be completed ({msg}). Please try again."


def analyze_crop_image(
    image: Image.Image,
    api_key: str,
    growth_stage: str,
    weather: str,
    output_language: str,
    severity: SeverityAnalysis,
) -> dict[str, Any]:
    """Call Gemini 2.5 Flash Vision with strict JSON Schema output."""
    cleaned_key = (api_key or "").strip()
    if not cleaned_key:
        return {
            "success": False,
            "error": (
                "No Gemini API key detected. Paste your free Google AI Studio key in the sidebar "
                "(or configure GEMINI_API_KEY in Streamlit Secrets / .env) for full AI diagnosis."
            ),
            "data": None,
        }

    try:
        client = genai.Client(api_key=cleaned_key)
        prepared_img = _prepare_api_image(image)
        prompt = _build_gemini_prompt(
            growth_stage=growth_stage,
            weather=weather,
            output_language=output_language,
            severity_pct=severity.infected_pct,
            severity_level=severity.severity_level,
        )

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[prepared_img, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=CropDiagnosisResult,
                temperature=0.2,
            ),
        )

        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            result_dict = parsed.model_dump()
        elif getattr(response, "text", None):
            raw_json = json.loads(response.text)
            result_dict = CropDiagnosisResult.model_validate(raw_json).model_dump()
        else:
            return {
                "success": False,
                "error": "Gemini returned an empty response. Please try another clear leaf image.",
                "data": None,
            }

        return {"success": True, "error": None, "data": result_dict}

    except Exception as exc:  # noqa: BLE001
        return {"success": False, "error": _classify_api_error(exc), "data": None}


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
    """Answer follow-up farmer/student questions grounded in the active diagnosis."""
    cleaned_key = (api_key or "").strip()
    if not cleaned_key:
        return False, "Please enter your Gemini API key in the sidebar to ask the AI Agronomist."

    cleaned_q = (question or "").strip()
    if not cleaned_q:
        return False, "Please enter a question first."

    prompt = (
        "You are an expert agricultural extension agronomist answering a follow-up question "
        "about a recently diagnosed crop leaf.\n\n"
        f"Active Case Context:\n"
        f"- Crop: {diagnosis.get('crop_name', 'Unknown')}\n"
        f"- Disease/Status: {diagnosis.get('disease_name', 'Unknown')} ({diagnosis.get('pathogen_type', 'None')})\n"
        f"- Measured Severity: {severity.infected_pct:.1f}% infected ({severity.severity_level}; "
        f"Chlorosis {severity.chlorosis_pct:.1f}%, Necrosis {severity.necrosis_pct:.1f}%)\n"
        f"- Spread Risk: {spread_risk.risk_level} ({spread_risk.risk_score}/100)\n"
        f"- Yield Loss Risk: {diagnosis.get('yield_loss_risk_pct', 0)}% | "
        f"Action Urgency: {diagnosis.get('action_urgency', 'Routine Monitoring')}\n"
        f"- Field Conditions: Growth Stage = {growth_stage}, Weather = {weather}\n\n"
        f"User Question: {cleaned_q}\n\n"
        f"Respond concisely (3-6 practical sentences or bullet points) in {output_language}. "
        "Include safety reminders if discussing sprays. Do not use emojis."
    )

    try:
        client = genai.Client(api_key=cleaned_key)
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.3),
        )
        answer = (getattr(response, "text", None) or "").strip()
        if not answer:
            return False, "The AI Agronomist returned an empty reply. Please try rephrasing your question."
        return True, answer
    except Exception as exc:  # noqa: BLE001
        return False, _classify_api_error(exc)


# ---------------------------------------------------------------------------
# Stage 4: Built-in Synthetic Sample Generator (Pillow + NumPy)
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
    """Create repeatable demo leaf presets cleanly with Pillow + NumPy."""
    if sample_key == "healthy":
        leaf_img, _ = _build_base_leaf(seed=101)
        return leaf_img.filter(ImageFilter.SMOOTH_MORE)

    if sample_key == "moderate_blight":
        leaf_img, leaf_mask = _build_base_leaf(seed=202)
        overlay = leaf_img.copy()
        draw = ImageDraw.Draw(overlay)
        for lx, ly, rx, ry in [
            (235, 175, 28, 24),
            (315, 255, 32, 26),
            (360, 185, 24, 20),
            (270, 275, 22, 18),
            (195, 235, 20, 17),
            (395, 240, 21, 18),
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
# Stage 5: Plotly Visualizations
# ---------------------------------------------------------------------------
def create_severity_gauge(infected_pct: float, severity_level: str) -> go.Figure:
    """Create a color-coded Severity Gauge chart with explicit dark-safe typography."""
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
                "bordercolor": "rgba(45, 106, 79, 0.25)",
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
        plot_bgcolor="rgba(255,255,255,0.65)",
        font=dict(family="sans-serif", color="#14241C"),
        xaxis=dict(
            title=dict(text="Scan Sequence", font=dict(color="#14241C")),
            tickfont=dict(color="#14241C"),
            gridcolor="rgba(45,106,79,0.12)",
        ),
        yaxis=dict(
            range=[0, 105],
            title=dict(text="Score / Percentage", font=dict(color="#14241C")),
            tickfont=dict(color="#14241C"),
            gridcolor="rgba(45,106,79,0.12)",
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
# Stage 6: Exportable PDF Report Generator (fpdf2 + Embedded Images)
# ---------------------------------------------------------------------------
def sanitize_pdf_text(text: Any, fallback: str = "") -> str:
    """Safely convert any text to Latin-1 for built-in fpdf2 fonts without crashing."""
    raw = str(text or "")
    for src, target in _UNICODE_REPLACEMENTS.items():
        raw = raw.replace(src, target)
    normalized = unicodedata.normalize("NFKD", raw)
    cleaned = normalized.encode("latin-1", errors="ignore").decode("latin-1").strip()
    return cleaned if cleaned else fallback


def _pil_to_png_stream(img: Image.Image, max_side: int = 640) -> io.BytesIO:
    """Convert a PIL image to an in-memory PNG stream for fpdf2 embedding."""
    rgb = img.convert("RGB")
    if max(rgb.size) > max_side:
        scale = max_side / float(max(rgb.size))
        rgb = rgb.resize(
            (max(1, int(rgb.width * scale)), max(1, int(rgb.height * scale))),
            Image.Resampling.LANCZOS,
        )
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    buf.seek(0)
    return buf


class _CropReportPDF(FPDF):
    """Branded agricultural PDF report layout."""

    def header(self) -> None:
        self.set_fill_color(30, 77, 43)
        self.rect(0, 0, 210, 24, style="F")
        self.set_xy(12, 6)
        self.set_font("helvetica", "B", 13)
        self.set_text_color(255, 255, 255)
        self.cell(0, 6, "Crop Disease Diagnosis, XAI Severity & Advisory Report", new_x="LMARGIN", new_y="NEXT")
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
            f"BSc Data Science & AI Decision-Support Report | Page {self.page_no()}",
            align="C",
        )


def _pdf_section_heading(pdf: _CropReportPDF, title: str) -> None:
    pdf.ln(3)
    pdf.set_fill_color(235, 242, 230)
    pdf.set_text_color(28, 43, 30)
    pdf.set_font("helvetica", "B", 11)
    pdf.cell(0, 8, sanitize_pdf_text(f"  {title}"), fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)


def _pdf_bullets(pdf: _CropReportPDF, items: list[str], fallback: str) -> None:
    pdf.set_font("helvetica", "", 9.5)
    pdf.set_text_color(35, 48, 37)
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
    if fallback.get("immediate_actions") or fallback.get("organic_remedies"):
        return fallback, True

    return diagnosis, True


def generate_pdf_report(
    diagnosis: dict[str, Any],
    severity: SeverityAnalysis,
    spread_risk: SpreadRiskResult,
    growth_stage: str,
    weather: str,
    output_language: str,
) -> bytes:
    """Build a complete multi-section PDF with embedded Original & Heatmap images."""
    pdf = _CropReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pdf.set_font("helvetica", "", 9)
    pdf.set_text_color(90, 105, 92)
    pdf.cell(
        0,
        6,
        sanitize_pdf_text(
            f"Generated: {timestamp} | Growth Stage: {growth_stage} | Weather: {weather} | UI Language: {output_language}"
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
                f"Note: {output_language} advisory is presented in English below for universal Latin-1 PDF font compatibility."
            ),
            new_x="LMARGIN",
            new_y="NEXT",
        )

    # 1. Summary Table
    _pdf_section_heading(pdf, "1. Diagnostic, Severity & Spread Risk Summary")
    summary_rows = [
        ("Crop Identified", diagnosis.get("crop_name", "Unknown")),
        ("Detected Condition", diagnosis.get("disease_name", "Unknown")),
        ("Pathogen Type", diagnosis.get("pathogen_type", "None")),
        (
            "AI Confidence",
            f"{diagnosis.get('confidence_label', 'N/A')} ({diagnosis.get('confidence_score', 0)}%)",
        ),
        ("Severity Classification", f"{severity.severity_level} ({severity.infected_pct:.2f}% infected)"),
        (
            "Leaf Tissue Breakdown",
            f"Healthy: {severity.healthy_pct:.1f}% | Chlorosis: {severity.chlorosis_pct:.1f}% | Necrosis: {severity.necrosis_pct:.1f}%",
        ),
        ("Disease Spread Risk", f"{spread_risk.risk_level} ({spread_risk.risk_score}/100)"),
        ("Est. Yield Impact Risk", f"{diagnosis.get('yield_loss_risk_pct', 0)}%"),
        ("Action Urgency", diagnosis.get("action_urgency", "Routine Monitoring")),
    ]
    for label, val in summary_rows:
        pdf.set_x(12)
        pdf.set_font("helvetica", "B", 9.5)
        pdf.set_fill_color(247, 249, 245)
        pdf.set_text_color(28, 43, 30)
        pdf.cell(62, 6.8, sanitize_pdf_text(label), border=1, fill=True)
        pdf.set_font("helvetica", "", 9.5)
        pdf.cell(124, 6.8, sanitize_pdf_text(val, "N/A"), border=1, new_x="LMARGIN", new_y="NEXT")

    # 2. Embedded XAI Visual Comparison (Original + Heatmap Overlay)
    _pdf_section_heading(pdf, "2. Explainable AI (XAI) Visual Leaf Analysis")
    orig_img = severity.original_resized
    heat_img = severity.heatmap_overlay_image
    aspect = orig_img.height / max(1.0, float(orig_img.width))
    box_w = 86.0
    box_h = box_w * aspect
    if box_h > 64.0:
        box_h = 64.0
        box_w = box_h / max(0.2, aspect)

    if pdf.get_y() + box_h + 18 > 275:
        pdf.add_page()

    img_y = pdf.get_y() + 1
    left_x = 14.0
    right_x = 110.0
    pdf.image(_pil_to_png_stream(orig_img), x=left_x, y=img_y, w=box_w, h=box_h)
    pdf.image(_pil_to_png_stream(heat_img), x=right_x, y=img_y, w=box_w, h=box_h)

    pdf.set_y(img_y + box_h + 1.5)
    pdf.set_font("helvetica", "I", 8.5)
    pdf.set_text_color(75, 90, 78)
    pdf.set_x(left_x)
    pdf.cell(box_w, 5, "Original Crop Leaf Image", align="C")
    pdf.set_x(right_x)
    pdf.cell(box_w, 5, "Severity Heatmap Overlay (Red/Yellow/Green)", align="C", new_x="LMARGIN", new_y="NEXT")

    # 3. Treatment & Advisory Sections
    _pdf_section_heading(pdf, "3. Immediate Action Steps")
    _pdf_bullets(
        pdf,
        advisory_src.get("immediate_actions", []),
        "Continue routine scouting and balanced irrigation.",
    )

    _pdf_section_heading(pdf, "4. Organic & Eco-Friendly Remedies")
    _pdf_bullets(
        pdf,
        advisory_src.get("organic_remedies", []),
        "Maintain organic soil amendments and beneficial microbes.",
    )

    _pdf_section_heading(pdf, "5. Chemical Treatment Options & Safety Warning")
    _pdf_bullets(
        pdf,
        advisory_src.get("chemical_treatments", []),
        "No chemical spray required at this stage.",
    )
    warning_txt = sanitize_pdf_text(advisory_src.get("chemical_safety_warning", ""))
    if warning_txt:
        pdf.set_x(12)
        pdf.set_fill_color(255, 243, 205)
        pdf.set_text_color(102, 77, 3)
        pdf.set_font("helvetica", "B", 8.5)
        pdf.multi_cell(186, 5.5, f"SAFETY WARNING: {warning_txt}", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")

    _pdf_section_heading(pdf, "6. Future Prevention & Cultural Practices")
    _pdf_bullets(
        pdf,
        advisory_src.get("prevention_tips", []),
        "Practice crop rotation and keep canopy airflow optimal.",
    )

    return bytes(pdf.output())


# ---------------------------------------------------------------------------
# Stage 7: Streamlit UI Helpers & Custom Theme CSS
# ---------------------------------------------------------------------------
def _inject_custom_css() -> None:
    """Apply the Misty Forest & Sage-Teal theme with strict Light/Dark contrast protection."""
    st.markdown(
        """
        <style>
            /* 1. Rich Misty Forest & Sage-Teal Gradient Background */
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

            /* 2. Guaranteed High-Contrast Typography (Excluding Hero Banner & Active Buttons) */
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

            /* Inline code badges (sidebar & main page) */
            .stApp code,
            [data-testid="stSidebar"] code {
                background-color: #D8E8DF !important;
                color: #14241C !important;
                border: 1px solid rgba(27, 67, 50, 0.20) !important;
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
                color: #F0F9F3 !important;
            }

            /* 4. Warm-Ivory Frosted Cards */
            .metric-card,
            .advisory-box,
            .method-card,
            .qa-card {
                background: rgba(250, 252, 250, 0.92) !important;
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
                font-size: 1.18rem;
                font-weight: 700;
                color: #14241C !important;
                line-height: 1.25;
            }
            .metric-sub {
                font-size: 0.8rem;
                color: #365243 !important;
                margin-top: 0.22rem;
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
            }
            .method-card h4 {
                color: #1B4332 !important;
                margin-top: 0;
                margin-bottom: 0.45rem;
            }
            .method-card p {
                color: #14241C !important;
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
                background: rgba(250, 252, 250, 0.92);
                border: 1px solid rgba(27, 67, 50, 0.18);
                border-radius: 10px;
                padding: 0.65rem 0.85rem;
            }
            [data-testid="stSidebar"] a {
                color: #1B4332 !important;
                font-weight: 700;
            }

            /* 6. File Uploader, Camera Input, Inputs & Dropdowns */
            [data-testid="stFileUploader"],
            [data-testid="stCameraInput"] {
                background: rgba(250, 252, 250, 0.92) !important;
                backdrop-filter: blur(10px);
                -webkit-backdrop-filter: blur(10px);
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
                background: #FFFFFF !important;
                color: #1B4332 !important;
                border-color: #2D6A4F !important;
                border-radius: 8px !important;
                font-weight: 600 !important;
            }

            [data-baseweb="select"],
            [data-baseweb="select"] > div,
            [data-baseweb="select"] div,
            [data-baseweb="base-input"],
            [data-baseweb="base-input"] > div,
            [data-baseweb="input"],
            [data-baseweb="input"] > div {
                background-color: #FAFDFB !important;
                color: #14241C !important;
            }
            [data-baseweb="select"] > div,
            [data-baseweb="input"] > div {
                border: 1px solid rgba(27, 67, 50, 0.30) !important;
                border-radius: 9px !important;
            }
            [data-baseweb="select"] *,
            [data-baseweb="input"] input,
            .stTextInput input {
                color: #14241C !important;
                -webkit-text-fill-color: #14241C !important;
                caret-color: #14241C !important;
            }
            [data-baseweb="select"] svg {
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

            /* 7. Primary & Secondary Buttons */
            button[kind="primary"],
            button[data-testid="stBaseButton-primary"],
            [data-testid="stDownloadButton"] button[kind="primary"],
            [data-testid="stDownloadButton"] button[data-testid="stBaseButton-primary"],
            [data-testid="stFormSubmitButton"] button {
                background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 100%) !important;
                color: #FFFFFF !important;
                border: none !important;
                border-radius: 10px !important;
                font-weight: 600 !important;
                box-shadow: 0 4px 14px rgba(27, 67, 50, 0.24) !important;
            }
            button[kind="primary"] *,
            button[data-testid="stBaseButton-primary"] *,
            [data-testid="stFormSubmitButton"] button * {
                color: #FFFFFF !important;
            }
            button[kind="secondary"],
            button[data-testid="stBaseButton-secondary"] {
                background: rgba(250, 252, 250, 0.92) !important;
                color: #14241C !important;
                border: 1px solid rgba(27, 67, 50, 0.30) !important;
                border-radius: 10px !important;
                font-weight: 600 !important;
            }
            button[kind="secondary"] *,
            button[data-testid="stBaseButton-secondary"] * {
                color: #14241C !important;
            }

            /* 8. Pill Tabs — Crisp Active & Inactive Contrast */
            [data-baseweb="tab-list"] {
                background: rgba(250, 252, 250, 0.55) !important;
                backdrop-filter: blur(8px);
                padding: 0.4rem 0.5rem !important;
                border-radius: 14px !important;
                border: 1px solid rgba(27, 67, 50, 0.18) !important;
                gap: 0.45rem !important;
            }
            [data-baseweb="tab"] {
                background: rgba(255, 255, 255, 0.78) !important;
                border: 1px solid rgba(27, 67, 50, 0.20) !important;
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

            /* 9. Expanders & Alerts (Light-Tinted Info/Success/Warning/Error) */
            [data-testid="stExpander"] {
                background: rgba(250, 252, 250, 0.92) !important;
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
                background: rgba(250, 252, 250, 0.92) !important;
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


def _render_metric_card(label: str, value: str, subtext: str = "", border_color: str = "#2E6F40") -> None:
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


def _render_sidebar() -> str:
    with st.sidebar:
        st.markdown("### API & System Config")
        sidebar_key = st.text_input(
            "Gemini API Key (Backup Input)",
            type="password",
            placeholder="AIza...",
            help="Checks st.secrets and .env first. Paste your free Google AI Studio key here if needed.",
        )
        resolved_key, source = resolve_gemini_api_key(st.secrets, sidebar_key)
        if resolved_key:
            st.success(f"Gemini API Active ({source})")
        else:
            st.warning("API Key Not Configured")
            st.caption(
                "Create a free key at [Google AI Studio](https://aistudio.google.com/apikey) "
                "and paste it above to enable AI Disease Detection."
            )

        st.divider()
        st.markdown("### Severity Scale")
        st.markdown(
            "- **Healthy:** `0% – 5%` infected\n"
            "- **Mild:** `5% – 20%` infected\n"
            "- **Moderate:** `20% – 50%` infected\n"
            "- **Severe:** `> 50%` infected"
        )

        st.divider()
        st.markdown("### Session Overview")
        history_count = len(st.session_state.get("scan_history", []))
        st.metric("Logged Field Scans", history_count)
        st.caption("**3rd-Year BSc Data Science & AI**\n\nGemini 2.5 Flash + NumPy XAI HSV Segmentation")

    return resolved_key


# ---------------------------------------------------------------------------
# Tab Renderers
# ---------------------------------------------------------------------------
def _render_tab_diagnosis(api_key: str) -> None:
    st.session_state.setdefault("uploader_key", 0)
    st.session_state.setdefault("scan_history", [])
    st.session_state.setdefault("qa_history", [])
    if st.session_state.pop("force_upload_mode", False):
        st.session_state["input_mode_radio"] = "Upload Photo"

    st.markdown('<div class="section-title">Step 1: Select Crop Image & Field Context</div>', unsafe_allow_html=True)
    upload_col, sample_col = st.columns([1.3, 1.3])

    with upload_col:
        input_mode = st.radio(
            "Image Capture Mode",
            ["Upload Photo", "Live Camera"],
            horizontal=True,
            key="input_mode_radio",
        )
        uploaded_file = None
        camera_photo = None
        if input_mode == "Upload Photo":
            uploaded_file = st.file_uploader(
                "Drag and drop a crop or leaf photo (JPG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
                key=f"crop_uploader_{st.session_state['uploader_key']}",
                help="Photograph a single leaf clearly against a contrasting surface for sharpest XAI masking.",
            )
        else:
            camera_photo = st.camera_input(
                "Capture a live crop or leaf photo",
                key=f"crop_camera_{st.session_state['uploader_key']}",
                help="Point your webcam or phone camera closely at a single crop leaf.",
            )

    with sample_col:
        st.markdown("**Or launch a built-in demo sample:**")
        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("Healthy Leaf", use_container_width=True):
                st.session_state["active_sample"] = "healthy"
                st.session_state["force_upload_mode"] = True
                st.session_state["uploader_key"] += 1
                st.rerun()
        with b2:
            if st.button("Early Blight", use_container_width=True):
                st.session_state["active_sample"] = "moderate_blight"
                st.session_state["force_upload_mode"] = True
                st.session_state["uploader_key"] += 1
                st.rerun()
        with b3:
            if st.button("Severe Rust", use_container_width=True):
                st.session_state["active_sample"] = "severe_rust"
                st.session_state["force_upload_mode"] = True
                st.session_state["uploader_key"] += 1
                st.rerun()
        st.caption("Synthetic biological samples generated cleanly via Pillow + NumPy.")

    # Context-Aware Inputs
    ctx1, ctx2, ctx3 = st.columns(3)
    with ctx1:
        growth_stage = st.selectbox("Crop Growth Stage", GROWTH_STAGES, index=1)
    with ctx2:
        weather = st.selectbox("Recent Weather", WEATHER_CONDITIONS, index=1)
    with ctx3:
        output_language = st.selectbox("Advisory Output Language", OUTPUT_LANGUAGES, index=0)

    selected_image: Image.Image | None = None
    image_label = ""

    active_capture = camera_photo if input_mode == "Live Camera" else uploaded_file
    if active_capture is not None:
        try:
            selected_image = Image.open(active_capture)
            selected_image.load()
            image_label = "Live Camera Capture" if input_mode == "Live Camera" else active_capture.name
        except (UnidentifiedImageError, OSError):
            st.error("Unable to read the captured image. Please try another valid JPG, PNG, or WEBP photo.")
            return
    elif input_mode == "Upload Photo":
        sample_key: SampleKey | None = st.session_state.get("active_sample")
        if sample_key in SAMPLE_OPTIONS:
            selected_image = generate_sample_leaf(sample_key)
            image_label = SAMPLE_OPTIONS[sample_key]["label"]

    if selected_image is None:
        prompt_msg = (
            "Allow camera access and capture a crop leaf photo above to begin."
            if input_mode == "Live Camera"
            else "Upload a crop leaf photo or choose one of the **3 demo samples** above to begin."
        )
        st.info(prompt_msg)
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
            f"Context: **{growth_stage}**, **{weather}**, **{output_language}**"
        )

    if analyze_clicked:
        with st.spinner("Running 3-Stage HSV Computer Vision segmentation..."):
            severity = assess_leaf_severity_xai(selected_image)

        if api_key:
            with st.spinner("Analyzing pathology & context-aware advisory with Gemini 2.5 Flash..."):
                ai_res = analyze_crop_image(
                    image=selected_image,
                    api_key=api_key,
                    growth_stage=growth_stage,
                    weather=weather,
                    output_language=output_language,
                    severity=severity,
                )
        else:
            ai_res = {
                "success": False,
                "error": (
                    "Gemini API key not configured. Displaying the 3-Stage XAI HSV Severity Pipeline "
                    "below—enter your free API key in the sidebar to unlock AI Disease Detection, "
                    "Spread Risk scoring, Yield Impact Risk, and localized Smart Advisory."
                ),
                "data": None,
            }

        spread_risk: SpreadRiskResult | None = None
        if ai_res["success"] and ai_res["data"] and ai_res["data"].get("is_plant_or_crop", True):
            ai_data = ai_res["data"]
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
            "severity": severity,
            "ai_res": ai_res,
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
                "Click **Analyze Crop Photo** to run the full pipeline:\n"
                "- **AI Validation, Yield Impact & Urgency** (`gemini-2.5-flash`)\n"
                "- **3-Stage XAI Visuals** (Original + Binary Lesion Mask + Heatmap Overlay)\n"
                "- **Spread Risk Score** combining severity, pathogen & weather\n"
                "- **Localized Smart Advisory**, **AI Agronomist Q&A** & **PDF Report**"
            )
        return

    severity = bundle["severity"]
    ai_res = bundle["ai_res"]
    spread_risk = bundle["spread_risk"]

    ai_data: dict[str, Any] | None = None
    if not ai_res["success"]:
        st.warning(ai_res["error"])
    else:
        ai_data = ai_res["data"]
        if not ai_data.get("is_plant_or_crop", True):
            reason = ai_data.get("rejection_reason", "This does not appear to be a plant or crop photo.")
            st.error(
                f"**Non-Plant Image Detected:** {reason}\n\n"
                "Please upload a clear crop leaf photo or select one of the built-in samples."
            )
            st.image(selected_image, caption="Uploaded Image", width=320)
            return

    # 1. AI Detection + Yield Impact + Urgency + Spread Risk Metrics
    if ai_data is not None and spread_risk is not None:
        st.markdown('<div class="section-title">1. AI Disease Detection, Yield Impact & Spread Risk</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        disease_name = ai_data.get("disease_name", "Unknown")
        d_color = "#2D6A4F" if disease_name.strip().lower() == "healthy" else "#C62828"

        with c1:
            _render_metric_card("Crop", ai_data.get("crop_name", "Unknown"), "Detected species")
        with c2:
            _render_metric_card("Disease", disease_name, "Pathology status", border_color=d_color)
        with c3:
            _render_metric_card("Pathogen", ai_data.get("pathogen_type", "None"), "Causal agent", border_color="#8C6239")
        with c4:
            _render_metric_card(
                "AI Confidence",
                f"{ai_data.get('confidence_score', 0)}%",
                f"Level: {ai_data.get('confidence_label', 'Medium')}",
                border_color="#1B4332",
            )

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        r1, r2, r3 = st.columns(3)
        yield_risk = int(ai_data.get("yield_loss_risk_pct", 0))
        yield_color = "#2D6A4F" if yield_risk <= 10 else ("#D97706" if yield_risk <= 35 else "#C62828")
        urgency = ai_data.get("action_urgency", "Routine Monitoring")
        urgency_color = (
            "#C62828" if "Immediate" in urgency else ("#D97706" if "Moderate" in urgency else "#2D6A4F")
        )

        with r1:
            _render_metric_card(
                "Spread Risk",
                spread_risk.risk_level,
                f"Risk Score: {spread_risk.risk_score}/100",
                border_color=spread_risk.risk_color,
            )
        with r2:
            _render_metric_card(
                "Est. Yield Impact Risk",
                f"{yield_risk}%",
                "Projected untreated loss",
                border_color=yield_color,
            )
        with r3:
            _render_metric_card(
                "Action Urgency",
                urgency,
                "Recommended response window",
                border_color=urgency_color,
            )

        st.caption(f"**Risk Assessment Factor:** {spread_risk.rationale}")
        if ai_data.get("visual_symptoms"):
            with st.expander("Observed Visual Symptoms", expanded=True):
                _render_advisory_list(ai_data["visual_symptoms"], "No symptoms detected.")

    # 2. 3-Stage Explainable AI (XAI) Visuals & Plotly Charts
    st.markdown('<div class="section-title">2. 3-Stage Computer Vision & XAI Severity Pipeline</div>', unsafe_allow_html=True)
    v1, v2, v3 = st.columns(3)
    with v1:
        st.image(severity.original_resized, caption="Stage 1: Original Leaf/Crop Image", use_container_width=True)
    with v2:
        st.image(
            severity.binary_mask_image,
            caption="Stage 2: Binary Lesion Mask (White = Diseased Tissue)",
            use_container_width=True,
        )
    with v3:
        st.image(
            severity.heatmap_overlay_image,
            caption="Stage 3: Severity Heatmap Overlay (Red=Necrosis, Yellow=Chlorosis, Green=Healthy)",
            use_container_width=True,
        )

    g_col, d_col, m_col = st.columns([1.15, 1.15, 1.0])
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
    with m_col:
        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
        _render_metric_card(
            "Severity Classification",
            severity.severity_level,
            f"Total Infected: {severity.infected_pct:.2f}%",
            border_color=severity.severity_color,
        )
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        _render_metric_card(
            "Pixel Breakdown",
            f"G: {severity.healthy_pct:.1f}% | Y: {severity.chlorosis_pct:.1f}% | R: {severity.necrosis_pct:.1f}%",
            f"{severity.total_leaf_pixels:,} segmented leaf pixels",
            border_color="#5A6E5D",
        )

    # 3. Context-Aware Smart Advisory & 4. Ask the AI Agronomist
    if ai_data is not None and spread_risk is not None:
        st.markdown(
            f'<div class="section-title">3. Smart Advisory ({bundle["output_language"]} | {bundle["growth_stage"]} | {bundle["weather"]})</div>',
            unsafe_allow_html=True,
        )
        t_imm, t_org, t_chem, t_prev = st.tabs(
            ["Immediate Action", "Organic Treatment", "Chemical Treatment", "Prevention"]
        )
        with t_imm:
            _render_advisory_list(ai_data.get("immediate_actions", []), "No immediate interventions required.")
        with t_org:
            _render_advisory_list(ai_data.get("organic_remedies", []), "Maintain organic soil nutrition.")
        with t_chem:
            if ai_data.get("chemical_safety_warning"):
                st.warning(f"**Safety Warning:** {ai_data['chemical_safety_warning']}")
            _render_advisory_list(ai_data.get("chemical_treatments", []), "No chemical treatment needed.")
        with t_prev:
            _render_advisory_list(ai_data.get("prevention_tips", []), "Continue regular scouting and crop rotation.")

        st.markdown('<div class="section-title">4. Ask the AI Agronomist (Follow-up Q&A)</div>', unsafe_allow_html=True)
        with st.form(key="agronomist_qa_form", clear_on_submit=True):
            qa_col1, qa_col2 = st.columns([3.2, 1.0])
            with qa_col1:
                user_question = st.text_input(
                    "Ask any follow-up question about this crop, disease, or treatment",
                    placeholder="e.g., Is neem oil safe during flowering, or what plant spacing helps prevent spread?",
                )
            with qa_col2:
                st.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
                ask_submitted = st.form_submit_button("Ask Agronomist", use_container_width=True)

        if ask_submitted and user_question.strip():
            with st.spinner("Consulting AI Agronomist..."):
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
                st.warning(reply)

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


def _render_tab_history() -> None:
    st.markdown('<div class="section-title">Field History & Session Analytics</div>', unsafe_allow_html=True)
    history: list[dict[str, Any]] = st.session_state.get("scan_history", [])

    if not history:
        st.info(
            "No crop scans have been logged yet in this session. Analyze a leaf in "
            "**Tab 1 — Disease Diagnosis & Severity** to populate field analytics and CSV export."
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
        _render_metric_card("Total Scans", str(total_scans), "Completed in session")
    with k2:
        _render_metric_card("Average Severity", f"{avg_severity:.1f}%", "Mean infected leaf area", border_color="#E65100")
    with k3:
        _render_metric_card("Top Pathogen", str(common_pathogen), "Most frequent causal agent", border_color="#8C6239")
    with k4:
        _render_metric_card("High/Critical Alerts", str(high_risk_count), "Scans needing urgent action", border_color="#C62828")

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
    st.markdown('<div class="section-title">Exportable Clinical PDF Report</div>', unsafe_allow_html=True)
    bundle: dict[str, Any] | None = st.session_state.get("active_analysis")

    if bundle is None or not bundle["ai_res"].get("success") or bundle.get("spread_risk") is None:
        st.info(
            "Run a complete AI + XAI diagnosis in **Tab 1 — Disease Diagnosis & Severity** "
            "(with a valid Gemini API key) to generate your exportable PDF report with embedded images."
        )
        return

    ai_data = bundle["ai_res"]["data"]
    if not ai_data.get("is_plant_or_crop", True):
        st.warning("The current image was flagged as a non-plant photo. Please analyze a valid crop leaf first.")
        return

    severity: SeverityAnalysis = bundle["severity"]
    spread_risk: SpreadRiskResult = bundle["spread_risk"]

    st.write(
        "Your formatted A4 diagnostic report includes the full pathology summary, context parameters, "
        "**embedded Original + Severity Heatmap Overlay images**, and the 4-pillar treatment plan."
    )

    p1, p2 = st.columns([1.2, 1.8])
    with p1:
        st.image(severity.heatmap_overlay_image, caption="Included in PDF: Severity Heatmap Overlay", use_container_width=True)
    with p2:
        _render_metric_card(
            "Report Ready",
            f"{ai_data.get('crop_name', 'Crop')} — {ai_data.get('disease_name', 'Diagnosis')}",
            f"Severity: {severity.severity_level} ({severity.infected_pct:.1f}%) | Spread Risk: {spread_risk.risk_level}",
        )
        st.markdown("<br>", unsafe_allow_html=True)
        pdf_bytes = generate_pdf_report(
            diagnosis=ai_data,
            severity=severity,
            spread_risk=spread_risk,
            growth_stage=bundle["growth_stage"],
            weather=bundle["weather"],
            output_language=bundle["output_language"],
        )
        slug = (ai_data.get("crop_name") or "crop").lower().replace(" ", "_")
        st.download_button(
            label="Download Diagnosis Report (PDF)",
            data=pdf_bytes,
            file_name=f"{slug}_xai_diagnosis_report.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )


def _render_tab_methodology() -> None:
    st.markdown('<div class="section-title">System Architecture & Data Science Methodology (Viva / Evaluation)</div>', unsafe_allow_html=True)
    st.write(
        "This system couples **Vision-Language AI (`gemini-2.5-flash`)** with **Deterministic HSV Color-Space Segmentation** "
        "and a **Context-Aware Epidemiological Risk Engine** to deliver explainable, quantitative crop diagnostics."
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            """
            <div class="method-card">
                <h4>1. Vision LLM & Guardrails</h4>
                <p><b>Gemini 2.5 Flash</b> enforces a strict Pydantic JSON Schema (<code>response_mime_type="application/json"</code>).</p>
                <p>Performs semantic plant validation (<code>is_plant_or_crop</code>), identifies crop, disease, pathogen, and generates localized English/Hindi/Marathi advisory.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            """
            <div class="method-card">
                <h4>2. HSV Segmentation Math</h4>
                <p>Pure vectorized <b>NumPy</b> maps RGB &rarr; HSV (Hue 0&deg;&ndash;360&deg;, Saturation 0&ndash;1, Value 0&ndash;1) without OpenCV C++ dependencies.</p>
                <p>Classifies pixels into <b>Healthy Green</b> (66&deg;&ndash;165&deg;), <b>Chlorosis</b> (34&deg;&ndash;66&deg;), and <b>Necrosis</b> (&lt;34&deg;, &ge;338&deg;, or dark enclosed spots).</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            """
            <div class="method-card">
                <h4>3. Spread Risk & XAI</h4>
                <p>Generates a <b>Binary Lesion Mask</b> and <b>Red/Yellow/Green Heatmap Overlay</b> for visual interpretability.</p>
                <p>Computes <b>Spread Risk (0&ndash;100)</b> from Infected % + Weather &times; Pathogen synergy + Growth Stage vulnerability.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">End-to-End Architecture Pipeline</div>', unsafe_allow_html=True)
    st.code(
        "Input Leaf Photo (JPG/PNG/WEBP or Sample) + Context (Growth Stage, Weather, Language)\n"
        "  ├──> [1] Pillow + NumPy HSV Computer Vision Engine\n"
        "  │       ├─ RGB -> HSV Transform: H = 60*((G-B)/delta mod 6), S = delta/Cmax, V = Cmax\n"
        "  │       ├─ Pixel Masks: Healthy (Green) | Chlorosis (Yellow) | Necrosis (Red/Brown)\n"
        "  │       ├─ Severity % = ((Chlorosis + Necrosis) / Total Leaf Pixels) * 100\n"
        "  │       └─ XAI Visuals: Stage 1 Original | Stage 2 Binary Mask | Stage 3 Heatmap Overlay\n"
        "  │\n"
        "  ├──> [2] Google Gemini 2.5 Flash Vision (Structured JSON Schema)\n"
        "  │       ├─ Non-Plant Guardrail -> Polite rejection if not agricultural foliage\n"
        "  │       └─ Crop + Disease + Pathogen + Confidence + Localized 4-Pillar Advisory\n"
        "  │\n"
        "  ├──> [3] Context-Aware Spread Risk Heuristic (0 - 100)\n"
        "  │       └─ Risk = Severity Component (50%) + Weather x Pathogen Matrix (35%) + Growth Stage (15%)\n"
        "  │\n"
        "  └──> [4] Analytics & Reporting\n"
        "          ├─ Session Field History (Pandas + Plotly Trend/Distribution + CSV Export)\n"
        "          └─ fpdf2 A4 Report (Latin-1 Safe + Embedded Original & Heatmap Images)",
        language="text",
    )

    st.markdown('<div class="section-title">Cloud-Safe Tech Stack</div>', unsafe_allow_html=True)
    st.table(
        pd.DataFrame(
            [
                {"Layer": "Frontend & State", "Library": "streamlit", "Role": "4-tab responsive dashboard, uploader, session history, secrets"},
                {"Layer": "Multimodal AI", "Library": "google-genai (gemini-2.5-flash)", "Role": "Guaranteed JSON pathology, plant guardrail, multilingual advisory"},
                {"Layer": "Computer Vision (XAI)", "Library": "pillow + numpy", "Role": "OpenCV-free HSV segmentation, binary lesion mask, heatmap overlay"},
                {"Layer": "Charts & Analytics", "Library": "plotly + pandas", "Role": "Severity gauge, pixel composition donut, session analytics & CSV"},
                {"Layer": "Report Export", "Library": "fpdf2", "Role": "Latin-1 safe A4 PDF report with embedded XAI leaf images"},
            ]
        )
    )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    _inject_custom_css()
    api_key = _render_sidebar()

    st.markdown(
        """
        <div class="hero-banner">
            <h1>AI-Based Crop Disease Detection, Severity Assessment & Smart Advisory System</h1>
            <p>Research-grade precision agriculture dashboard combining Gemini 2.5 Flash Vision, 3-stage NumPy HSV Explainable AI, context-aware spread risk scoring, and clinical PDF reporting.</p>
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
