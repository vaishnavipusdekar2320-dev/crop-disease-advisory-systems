"""AI Disease Detection & Smart Advisory module using Google Gemini Vision."""

from __future__ import annotations

import json
import os
from typing import Any, Literal

from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

MODEL_NAME = "gemini-2.5-flash"
MAX_IMAGE_SIDE = 1024


class CropDiagnosisResult(BaseModel):
    """Structured JSON schema returned by Gemini Vision for crop leaf analysis."""

    is_plant_or_crop: bool = Field(
        description=(
            "True if the image shows a plant, crop, leaf, stem, fruit, or agricultural "
            "foliage (including realistic leaf illustrations or lab leaf samples). "
            "False if the image shows people, animals, vehicles, documents, indoor objects, or non-plant scenes."
        )
    )
    rejection_reason: str = Field(
        default="",
        description=(
            "If is_plant_or_crop is False, provide a polite one-sentence explanation of what "
            "the image appears to be instead and ask for a clear crop/leaf photo. Empty if True."
        ),
    )
    crop_name: str = Field(
        default="Unknown Crop",
        description="Identified crop or plant species name (e.g., Tomato, Potato, Rice, Wheat, Maize).",
    )
    disease_name: str = Field(
        default="Unknown",
        description="Specific disease or condition name, or 'Healthy' if no disease is visible.",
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
        description="Primary cause category. Use 'None' if the plant is healthy.",
    )
    confidence_score: int = Field(
        default=0,
        ge=0,
        le=100,
        description="Diagnostic confidence percentage from 0 to 100.",
    )
    confidence_label: Literal["High", "Medium", "Low"] = Field(
        default="Medium",
        description="Qualitative confidence rating: High, Medium, or Low.",
    )
    visual_symptoms: list[str] = Field(
        default_factory=list,
        description="2 to 4 concise visual symptoms observed on the foliage.",
    )
    immediate_actions: list[str] = Field(
        default_factory=list,
        description="3 to 5 practical immediate steps the farmer or grower should take.",
    )
    organic_remedies: list[str] = Field(
        default_factory=list,
        description="3 to 5 eco-friendly or organic treatment options.",
    )
    chemical_treatments: list[str] = Field(
        default_factory=list,
        description=(
            "3 to 5 chemical treatment options with general active ingredient guidance "
            "and standard dilution/application precautions. Use ['No chemical treatment needed; plant appears healthy.'] if healthy."
        ),
    )
    chemical_safety_warning: str = Field(
        default=(
            "Always wear protective gloves and a mask, follow manufacturer label instructions, "
            "and observe recommended pre-harvest intervals before applying any crop protection product."
        ),
        description="Concise safety warning regarding PPE, dosage, and label compliance.",
    )
    prevention_tips: list[str] = Field(
        default_factory=list,
        description="3 to 5 long-term cultural and preventive farming practices.",
    )


def _prepare_image(image: Image.Image) -> Image.Image:
    """Convert image to RGB and resize smoothly for fast, reliable API inference."""
    rgb_image = image.convert("RGB")
    width, height = rgb_image.size
    max_dim = max(width, height)
    if max_dim > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / float(max_dim)
        new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        rgb_image = rgb_image.resize(new_size, Image.Resampling.LANCZOS)
    return rgb_image


def _build_prompt() -> str:
    """Create a clear domain prompt for agricultural pathology diagnosis."""
    return (
        "You are an expert agricultural plant pathologist and agronomy advisor. "
        "Examine the provided image carefully.\n\n"
        "Step 1 — Validation:\n"
        "Determine whether this image shows a plant, crop, leaf, stem, or agricultural foliage "
        "(note: clean isolated leaf photos on white backgrounds or botanical leaf illustrations/samples "
        "should still be treated as valid plant/leaf images).\n"
        "If it is NOT a plant or crop image (e.g., selfie, car, text screenshot, animal, furniture), "
        "set is_plant_or_crop=false, write a polite rejection_reason asking for a crop or leaf photo, "
        "and keep advisory lists brief.\n\n"
        "Step 2 — Diagnosis & Smart Advisory (when is_plant_or_crop=true):\n"
        "- Identify the crop_name (e.g., Tomato, Potato, Wheat, Maize, Rice, Apple, or general plant name if ambiguous).\n"
        "- Identify the disease_name (or 'Healthy' if foliage is clean and green).\n"
        "- Classify pathogen_type strictly as one of: Fungal, Bacterial, Viral, Pest, Nutrient Deficiency, or None.\n"
        "- Provide confidence_score (0-100) and confidence_label (High, Medium, Low).\n"
        "- List clear, practical, beginner-friendly visual_symptoms, immediate_actions, organic_remedies, "
        "chemical_treatments (with active ingredients and safety notes), chemical_safety_warning, and prevention_tips.\n"
        "- Keep all text clear, plain, and free of emojis."
    )


def _classify_api_error(exc: Exception) -> str:
    """Translate raw Gemini SDK/network exceptions into friendly user messages."""
    msg = str(exc)
    lower = msg.lower()
    if "api_key_invalid" in lower or "api key not valid" in lower or "401" in lower or "403" in lower:
        return (
            "Your Gemini API key appears invalid or lacks permission. "
            "Please check the key in the sidebar or your Streamlit Secrets / .env configuration."
        )
    if "429" in lower or "quota" in lower or "resource_exhausted" in lower or "rate limit" in lower:
        return (
            "The Gemini API rate limit or free-tier quota was reached. "
            "Please wait a minute and try again, or verify your Google AI Studio quota."
        )
    if "timeout" in lower or "connection" in lower or "network" in lower or "dns" in lower:
        return (
            "Could not reach the Gemini Vision service due to a network or timeout issue. "
            "Please check your internet connection and try again."
        )
    return f"AI analysis could not be completed right now ({msg}). Please try again."


def analyze_crop_image(image: Image.Image, api_key: str) -> dict[str, Any]:
    """Analyze a crop/leaf image using Gemini 2.5 Flash with guaranteed JSON schema output.

    Returns a dictionary with keys:
      - success (bool)
      - error (str | None)
      - data (dict | None) matching CropDiagnosisResult fields
    """
    cleaned_key = (api_key or "").strip()
    if not cleaned_key:
        return {
            "success": False,
            "error": (
                "No Gemini API key was found. Enter your free Google Gemini API key in the "
                "sidebar (or configure GEMINI_API_KEY in Streamlit Secrets)."
            ),
            "data": None,
        }

    try:
        prepared_img = _prepare_image(image)
        # Pass the key explicitly so sidebar input works without mutating global env state,
        # while also keeping compatibility if env is unset.
        client = genai.Client(api_key=cleaned_key)

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[prepared_img, _build_prompt()],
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
            raw_data = json.loads(response.text)
            validated = CropDiagnosisResult.model_validate(raw_data)
            result_dict = validated.model_dump()
        else:
            return {
                "success": False,
                "error": "The AI model returned an empty response. Please try another clear leaf photo.",
                "data": None,
            }

        return {"success": True, "error": None, "data": result_dict}

    except Exception as exc:  # noqa: BLE001 - intentional top-level UI error boundary
        return {
            "success": False,
            "error": _classify_api_error(exc),
            "data": None,
        }


def resolve_gemini_api_key(st_secrets: Any, sidebar_key: str = "") -> tuple[str, str]:
    """Resolve GEMINI_API_KEY cleanly from sidebar -> st.secrets -> environment/.env.

    Returns (api_key, source_label).
    """
    if sidebar_key and sidebar_key.strip():
        return sidebar_key.strip(), "Sidebar Input"

    try:
        if st_secrets is not None and "GEMINI_API_KEY" in st_secrets:
            secret_val = str(st_secrets["GEMINI_API_KEY"]).strip()
            if secret_val and secret_val != "your-google-gemini-api-key-here":
                return secret_val, "Streamlit Secrets"
    except Exception:  # noqa: BLE001 - st.secrets may raise if secrets file is absent
        pass

    env_val = os.getenv("GEMINI_API_KEY", "").strip()
    if env_val and env_val != "your-google-gemini-api-key-here":
        return env_val, "Environment / .env"

    return "", "Not Configured"
