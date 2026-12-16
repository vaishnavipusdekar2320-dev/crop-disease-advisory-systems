"""AI-Based Crop Disease Detection, Severity Assessment & Smart Advisory System.

Main Streamlit web application combining:
  - Google Gemini Vision (gemini-2.5-flash) for structured JSON crop pathology & advisory
  - Pillow + NumPy HSV color segmentation for quantitative lesion severity analysis
  - Plotly interactive severity gauge and tissue composition charts
  - fpdf2 sanitized PDF diagnostic report export
"""

from __future__ import annotations

import hashlib
import html
import io
from typing import Any

from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError
import streamlit as st

from src.ai_analyzer import analyze_crop_image, resolve_gemini_api_key
from src.charts import create_severity_gauge, create_tissue_breakdown_chart
from src.pdf_report import generate_pdf_report
from src.sample_generator import SAMPLE_OPTIONS, SampleKey, generate_sample_leaf
from src.severity_assessment import SeverityMetrics, assess_leaf_severity

# Load local .env if present (safe no-op on Streamlit Community Cloud)
load_dotenv()

st.set_page_config(
    page_title="CropCare AI | Disease Detection & Smart Advisory",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    """Apply a clean, modern green/earth-tone theme with custom metric & advisory cards."""
    st.markdown(
        """
        <style>
            .stApp {
                background-color: #F7F9F5;
            }
            .hero-banner {
                background: linear-gradient(135deg, #1E4D2B 0%, #2E6F40 60%, #4A8B5C 100%);
                color: #FFFFFF;
                padding: 1.5rem 2rem;
                border-radius: 14px;
                margin-bottom: 1.25rem;
                box-shadow: 0 6px 18px rgba(30, 77, 43, 0.14);
            }
            .hero-banner h1 {
                margin: 0;
                font-size: 1.85rem;
                font-weight: 700;
                letter-spacing: -0.02em;
                color: #FFFFFF;
            }
            .hero-banner p {
                margin: 0.45rem 0 0 0;
                font-size: 0.98rem;
                color: #E6F2E8;
            }
            .metric-card {
                background-color: #FFFFFF;
                border: 1px solid #DCE6D8;
                border-left: 5px solid #2E6F40;
                border-radius: 10px;
                padding: 0.95rem 1.1rem;
                box-shadow: 0 2px 8px rgba(28, 43, 30, 0.04);
                height: 100%;
            }
            .metric-label {
                font-size: 0.78rem;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: #5A6E5D;
                font-weight: 600;
                margin-bottom: 0.25rem;
            }
            .metric-value {
                font-size: 1.28rem;
                font-weight: 700;
                color: #1C2B1E;
                line-height: 1.25;
            }
            .metric-sub {
                font-size: 0.82rem;
                color: #5A6E5D;
                margin-top: 0.2rem;
            }
            .advisory-box {
                background-color: #FFFFFF;
                border: 1px solid #DCE6D8;
                border-radius: 10px;
                padding: 1.1rem 1.3rem;
                margin-top: 0.35rem;
            }
            .advisory-box ul {
                margin: 0.25rem 0 0 1.1rem;
                padding: 0;
            }
            .advisory-box li {
                margin-bottom: 0.45rem;
                color: #1C2B1E;
                line-height: 1.48;
            }
            .section-title {
                font-size: 1.15rem;
                font-weight: 700;
                color: #1E4D2B;
                margin-top: 0.5rem;
                margin-bottom: 0.65rem;
            }
            .method-card {
                background-color: #FFFFFF;
                border: 1px solid #DCE6D8;
                border-radius: 12px;
                padding: 1.25rem;
                height: 100%;
                box-shadow: 0 2px 8px rgba(28, 43, 30, 0.04);
            }
            .method-card h4 {
                color: #1E4D2B;
                margin-top: 0;
                margin-bottom: 0.5rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _image_signature(image: Image.Image, label: str) -> str:
    """Create a deterministic cache key for the currently selected image."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    digest = hashlib.sha256(buf.getvalue()).hexdigest()[:16]
    return f"{label}:{digest}"


@st.cache_data(show_spinner=False)
def _get_cached_sample(sample_key: SampleKey) -> Image.Image:
    """Cache generated demo leaves across reruns."""
    return generate_sample_leaf(sample_key)


def _render_sidebar() -> str:
    """Render sidebar configuration, API key fallback input, and severity legend."""
    with st.sidebar:
        st.markdown("### Configuration")
        sidebar_api_key = st.text_input(
            "Gemini API Key (Optional Override)",
            type="password",
            placeholder="AIza...",
            help=(
                "The app checks Streamlit Secrets and .env automatically. "
                "Paste a free Google AI Studio key here if not pre-configured."
            ),
        )

        resolved_key, source_label = resolve_gemini_api_key(st.secrets, sidebar_api_key)
        if resolved_key:
            st.success(f"API Key Active ({source_label})")
        else:
            st.warning("API Key Not Configured")
            st.caption(
                "Get a free key at [Google AI Studio](https://aistudio.google.com/apikey) "
                "and paste it above to enable AI Disease Detection."
            )

        st.divider()
        st.markdown("### Severity Scale")
        st.markdown(
            """
            - **Healthy:** `0% – 5%` infected area
            - **Mild:** `5% – 20%` infected area
            - **Moderate:** `20% – 50%` infected area
            - **Severe:** `> 50%` infected area
            """
        )

        st.divider()
        st.markdown("### Project Details")
        st.caption(
            "**3rd-Year BSc Data Science & AI**\n\n"
            "Combines **Gemini 2.5 Flash** vision reasoning with **NumPy HSV segmentation** "
            "for quantitative leaf severity scoring."
        )

    return resolved_key


def _render_metric_card(label: str, value: str, subtext: str = "", border_color: str = "#2E6F40") -> None:
    """Render a clean HTML metric card."""
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    safe_sub = html.escape(str(subtext))
    st.markdown(
        f"""
        <div class="metric-card" style="border-left-color: {border_color};">
            <div class="metric-label">{safe_label}</div>
            <div class="metric-value">{safe_value}</div>
            <div class="metric-sub">{safe_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_advisory_list(items: list[str], empty_msg: str) -> None:
    """Render structured bullet recommendations inside a clean card."""
    clean = [item.strip() for item in (items or []) if item and item.strip()]
    if not clean:
        st.info(empty_msg)
        return
    bullets_html = "".join(f"<li>{html.escape(item)}</li>" for item in clean)
    st.markdown(f'<div class="advisory-box"><ul>{bullets_html}</ul></div>', unsafe_allow_html=True)


def _render_diagnosis_section(
    selected_image: Image.Image,
    image_label: str,
    api_key: str,
) -> None:
    """Run and display AI Disease Detection, Severity Assessment, Advisory, and PDF export."""
    sig = _image_signature(selected_image, image_label)

    # Clear cached AI output if user switched images
    if st.session_state.get("last_sig") != sig:
        st.session_state["last_sig"] = sig
        st.session_state["ai_response"] = None
        st.session_state["severity_metrics"] = None

    col_action, col_hint = st.columns([1.4, 2.6])
    with col_action:
        analyze_clicked = st.button(
            "Analyze Crop Photo",
            type="primary",
            use_container_width=True,
        )
    with col_hint:
        st.caption(
            f"Loaded image: **{image_label}** ({selected_image.width} x {selected_image.height} px). "
            "Click **Analyze Crop Photo** to run AI diagnosis and HSV severity segmentation."
        )

    if analyze_clicked:
        with st.spinner("Running Data Science HSV leaf segmentation..."):
            st.session_state["severity_metrics"] = assess_leaf_severity(selected_image)

        if api_key:
            with st.spinner("Consulting Gemini 2.5 Flash Vision for crop pathology & advisory..."):
                st.session_state["ai_response"] = analyze_crop_image(selected_image, api_key)
        else:
            st.session_state["ai_response"] = {
                "success": False,
                "error": (
                    "Gemini API key is not configured yet. Showing the NumPy/Pillow HSV Severity "
                    "Assessment preview below—add your free API key in the sidebar to unlock AI "
                    "Disease Identification, Plant Validation, and the Smart Advisory Plan."
                ),
                "data": None,
            }

    severity: SeverityMetrics | None = st.session_state.get("severity_metrics")
    ai_response: dict[str, Any] | None = st.session_state.get("ai_response")

    if severity is None and ai_response is None:
        # Show clean preview of uploaded/selected image before running analysis
        preview_col, info_col = st.columns([1.2, 1.8])
        with preview_col:
            st.image(selected_image, caption=f"Selected Image: {image_label}", use_container_width=True)
        with info_col:
            st.info(
                "Ready to analyze! Press **Analyze Crop Photo** above to:\n"
                "1. Validate that the image shows a plant or crop leaf.\n"
                "2. Detect the crop species, disease, pathogen type, and confidence.\n"
                "3. Measure exact infected leaf area (%) via NumPy HSV segmentation.\n"
                "4. Generate immediate, organic, chemical, and preventive advice + PDF report."
            )
        return

    # Handle AI responses & non-plant validation gracefully
    ai_data: dict[str, Any] | None = None
    if ai_response is not None:
        if not ai_response["success"]:
            st.warning(ai_response["error"])
        else:
            ai_data = ai_response["data"]
            if not ai_data.get("is_plant_or_crop", True):
                rejection = ai_data.get(
                    "rejection_reason",
                    "This image does not appear to show a crop or plant leaf.",
                )
                st.error(
                    f"**Not a Crop / Plant Image Detected:** {rejection}\n\n"
                    "Please upload a clear photo of a plant leaf or choose one of the built-in sample leaves above."
                )
                st.image(selected_image, caption="Uploaded Image", width=340)
                return

    # 1. AI Disease Detection Metric Cards
    if ai_data is not None:
        st.markdown('<div class="section-title">1. AI Disease Detection</div>', unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        disease_name = ai_data.get("disease_name", "Unknown")
        is_healthy_ai = disease_name.strip().lower() == "healthy"
        disease_color = "#2E7D32" if is_healthy_ai else "#C62828"

        with m1:
            _render_metric_card("Crop Identified", ai_data.get("crop_name", "Unknown"), "Detected plant species")
        with m2:
            _render_metric_card(
                "Disease Status",
                disease_name,
                "Pathology classification",
                border_color=disease_color,
            )
        with m3:
            _render_metric_card(
                "Pathogen Type",
                ai_data.get("pathogen_type", "None"),
                "Primary causal agent",
                border_color="#8C6239",
            )
        with m4:
            conf_label = ai_data.get("confidence_label", "Medium")
            conf_score = ai_data.get("confidence_score", 0)
            _render_metric_card(
                "AI Confidence",
                f"{conf_score}%",
                f"Confidence Level: {conf_label}",
                border_color="#1E4D2B",
            )

        symptoms = ai_data.get("visual_symptoms", [])
        if symptoms:
            with st.expander("Observed Visual Symptoms", expanded=True):
                _render_advisory_list(symptoms, "No visual symptoms observed.")

    # 2. Data Science Severity Assessment
    if severity is not None:
        st.markdown('<div class="section-title">2. Data Science Severity Assessment (NumPy HSV Segmentation)</div>', unsafe_allow_html=True)

        img_col1, img_col2, chart_col = st.columns([1.05, 1.05, 1.2])
        with img_col1:
            st.image(selected_image, caption="Original Crop Image", use_container_width=True)
        with img_col2:
            st.image(
                severity.overlay_image,
                caption="Lesion Segmentation Mask (Crimson = Infected, Emerald = Healthy)",
                use_container_width=True,
            )
        with chart_col:
            st.plotly_chart(
                create_severity_gauge(severity.infected_pct, severity.severity_level),
                use_container_width=True,
            )
            st.plotly_chart(
                create_tissue_breakdown_chart(severity.healthy_pct, severity.infected_pct),
                use_container_width=True,
            )

        s1, s2, s3, s4 = st.columns(4)
        with s1:
            _render_metric_card(
                "Severity Level",
                severity.severity_level,
                "0-5% Healthy | 5-20% Mild | 20-50% Mod | >50% Sev",
                border_color=severity.severity_color,
            )
        with s2:
            _render_metric_card(
                "Infected Area",
                f"{severity.infected_pct:.2f}%",
                f"{severity.infected_pixels:,} discolored pixels",
                border_color=severity.severity_color,
            )
        with s3:
            _render_metric_card(
                "Healthy Leaf Area",
                f"{severity.healthy_pct:.2f}%",
                f"{severity.healthy_pixels:,} chlorophyll pixels",
                border_color="#2E7D32",
            )
        with s4:
            _render_metric_card(
                "Segmented Leaf Pixels",
                f"{severity.total_leaf_pixels:,}",
                f"Out of {severity.total_image_pixels:,} image pixels",
                border_color="#5A6E5D",
            )

    # 3. Smart Advisory System & Downloadable PDF Report
    if ai_data is not None and severity is not None:
        st.markdown('<div class="section-title">3. Smart Advisory System</div>', unsafe_allow_html=True)

        adv_tab1, adv_tab2, adv_tab3, adv_tab4 = st.tabs(
            [
                "Immediate Action Steps",
                "Organic / Eco-Friendly Remedies",
                "Chemical Treatment Options",
                "Future Prevention Tips",
            ]
        )

        with adv_tab1:
            _render_advisory_list(
                ai_data.get("immediate_actions", []),
                "No urgent interventions required; maintain regular scouting.",
            )

        with adv_tab2:
            _render_advisory_list(
                ai_data.get("organic_remedies", []),
                "Maintain compost-rich soil and natural biodiversity.",
            )

        with adv_tab3:
            safety_warning = ai_data.get("chemical_safety_warning", "")
            if safety_warning:
                st.warning(f"**Dosage & Safety Warning:** {safety_warning}")
            _render_advisory_list(
                ai_data.get("chemical_treatments", []),
                "No chemical treatment needed.",
            )

        with adv_tab4:
            _render_advisory_list(
                ai_data.get("prevention_tips", []),
                "Continue good agronomic practices and crop rotation.",
            )

        st.divider()
        pdf_bytes = generate_pdf_report(ai_data, severity)
        crop_slug = (ai_data.get("crop_name") or "crop").lower().replace(" ", "_")
        dl_col, _ = st.columns([1.4, 2.6])
        with dl_col:
            st.download_button(
                label="Download Diagnosis Report (PDF)",
                data=pdf_bytes,
                file_name=f"{crop_slug}_diagnosis_report.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )


def _render_about_tab() -> None:
    """Explain the architecture, Data Science segmentation workflow, and tech stack for evaluation."""
    st.markdown('<div class="section-title">System Architecture & Data Science Methodology</div>', unsafe_allow_html=True)
    st.write(
        "This project integrates **Multimodal Generative AI** with **Classical Computer Vision (HSV Color Space Segmentation)** "
        "to move beyond simple disease classification—providing quantitative severity scoring and actionable agronomy guidance."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="method-card">
                <h4>1. Image Input & Guardrails</h4>
                <p>Users upload any crop photo (JPG, PNG, WEBP) or test built-in synthetic samples generated via Pillow & NumPy.</p>
                <p>Gemini Vision first performs semantic validation (<code>is_plant_or_crop</code>) so non-plant photos are politely rejected without crashing.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="method-card">
                <h4>2. AI Pathology & Schema</h4>
                <p><b>Google Gemini 2.5 Flash</b> analyzes leaf lesions, spot geometry, and discoloration using strict JSON Schema output (<code>Pydantic</code>).</p>
                <p>Outputs Crop Name, Disease, Pathogen Type (Fungal/Bacterial/Viral/Pest/Nutrient), Confidence, and structured 4-part Smart Advisory.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="method-card">
                <h4>3. HSV Severity Pipeline</h4>
                <p>Pure vectorized <b>NumPy</b> converts RGB pixels to <b>HSV</b> (Hue, Saturation, Value) without heavy C++ dependencies.</p>
                <p>Chlorophyll green (66°-165°) is separated from chlorotic/necrotic/rust hues to compute exact <b>Infected Area (%)</b> and render a lesion overlay mask.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-title">End-to-End Processing Pipeline</div>', unsafe_allow_html=True)
    st.code(
        "Leaf Photo (JPG/PNG/WEBP or Built-in Sample)\n"
        "   ├──> [Branch A: Gemini 2.5 Flash Vision (JSON Schema)]\n"
        "   │       ├─ Plant Validation (is_plant_or_crop)\n"
        "   │       ├─ Crop + Disease + Pathogen + Confidence\n"
        "   │       └─ 4-Pillar Advisory (Immediate / Organic / Chemical / Prevention)\n"
        "   │\n"
        "   ├──> [Branch B: NumPy + Pillow HSV Segmentation]\n"
        "   │       ├─ RGB -> HSV Vectorized Transform\n"
        "   │       ├─ Leaf Foreground & Lesion Masking\n"
        "   │       ├─ Infected % = (Infected Pixels / Total Leaf Pixels) * 100\n"
        "   │       └─ Severity Tier: Healthy (0-5%), Mild (5-20%), Moderate (20-50%), Severe (>50%)\n"
        "   │\n"
        "   └──> [Reporting Layer]\n"
        "           ├─ Plotly Severity Gauge & Tissue Breakdown\n"
        "           └─ Sanitized fpdf2 Downloadable PDF Report",
        language="text",
    )

    st.markdown('<div class="section-title">Lightweight Tech Stack</div>', unsafe_allow_html=True)
    st.table(
        [
            {"Layer": "Web Framework", "Technology": "Streamlit", "Purpose": "Responsive UI, file uploader, secrets & state management"},
            {"Layer": "AI Vision Engine", "Technology": "google-genai (gemini-2.5-flash)", "Purpose": "Structured JSON disease detection & agronomy advisory"},
            {"Layer": "Data Science / CV", "Technology": "Pillow + NumPy", "Purpose": "OpenCV-free HSV color segmentation & lesion overlay"},
            {"Layer": "Visualization", "Technology": "Plotly", "Purpose": "Interactive severity gauge & tissue composition charts"},
            {"Layer": "Report Export", "Technology": "fpdf2", "Purpose": "Latin-1 sanitized downloadable PDF diagnosis report"},
        ]
    )


def main() -> None:
    """Entry point for the Streamlit application."""
    _inject_custom_css()
    api_key = _render_sidebar()

    st.markdown(
        """
        <div class="hero-banner">
            <h1>AI-Based Crop Disease Detection, Severity Assessment & Smart Advisory System</h1>
            <p>Upload any crop leaf photo or test a built-in sample for instant AI pathology diagnosis, NumPy HSV lesion quantification, and downloadable treatment guidance.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    main_tab, about_tab = st.tabs(["Diagnosis & Smart Advisory", "About & Methodology"])

    with main_tab:
        st.session_state.setdefault("uploader_key", 0)
        st.markdown('<div class="section-title">Select a Crop Leaf Image</div>', unsafe_allow_html=True)
        upload_col, sample_col = st.columns([1.35, 1.25])

        with upload_col:
            uploaded_file = st.file_uploader(
                "Drag and drop a crop or leaf photo (JPG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
                key=f"crop_uploader_{st.session_state['uploader_key']}",
                help="For best severity accuracy, photograph a single leaf against a plain or contrasting background.",
            )

        with sample_col:
            st.markdown("**Or try a built-in demo sample (for live presentations):**")
            b1, b2, b3 = st.columns(3)
            with b1:
                if st.button("Healthy Leaf", use_container_width=True):
                    st.session_state["active_sample"] = "healthy"
                    st.session_state["uploader_key"] += 1
                    st.rerun()
            with b2:
                if st.button("Early Blight", use_container_width=True):
                    st.session_state["active_sample"] = "moderate_blight"
                    st.session_state["uploader_key"] += 1
                    st.rerun()
            with b3:
                if st.button("Severe Rust", use_container_width=True):
                    st.session_state["active_sample"] = "severe_rust"
                    st.session_state["uploader_key"] += 1
                    st.rerun()
            st.caption("Built-in samples are generated cleanly with Pillow + NumPy.")

        selected_image: Image.Image | None = None
        image_label = ""

        if uploaded_file is not None:
            try:
                selected_image = Image.open(uploaded_file)
                selected_image.load()
                image_label = uploaded_file.name
            except (UnidentifiedImageError, OSError):
                st.error("The uploaded file could not be read as a valid image. Please upload a valid JPG, PNG, or WEBP file.")
                selected_image = None
        else:
            sample_key: SampleKey | None = st.session_state.get("active_sample")
            if sample_key in SAMPLE_OPTIONS:
                selected_image = _get_cached_sample(sample_key)
                image_label = SAMPLE_OPTIONS[sample_key]["label"]

        if selected_image is not None:
            _render_diagnosis_section(selected_image, image_label, api_key)
        else:
            st.info(
                "Upload a leaf photo on the left or click one of the **3 sample buttons** on the right to get started."
            )

    with about_tab:
        _render_about_tab()


if __name__ == "__main__":
    main()
