"""Downloadable PDF Diagnosis Report generator using fpdf2 with Latin-1 sanitization."""

from __future__ import annotations

import unicodedata
from datetime import datetime
from typing import Any

from fpdf import FPDF

from src.severity_assessment import SeverityMetrics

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


def sanitize_pdf_text(text: Any) -> str:
    """Convert arbitrary text (including emojis/smart punctuation) safely to Latin-1."""
    raw = str(text or "")
    for src, target in _UNICODE_REPLACEMENTS.items():
        raw = raw.replace(src, target)
    normalized = unicodedata.normalize("NFKD", raw)
    return normalized.encode("latin-1", errors="ignore").decode("latin-1").strip()


class _ReportPDF(FPDF):
    """Custom PDF document with clean green agricultural header and page footer."""

    def header(self) -> None:
        self.set_fill_color(46, 111, 64)
        self.rect(0, 0, 210, 24, style="F")
        self.set_xy(12, 6)
        self.set_font("helvetica", "B", 14)
        self.set_text_color(255, 255, 255)
        self.cell(0, 6, sanitize_pdf_text("Crop Disease Diagnosis & Smart Advisory Report"), new_x="LMARGIN", new_y="NEXT")
        self.set_x(12)
        self.set_font("helvetica", "", 9)
        self.set_text_color(228, 242, 230)
        self.cell(0, 5, sanitize_pdf_text("AI-Based Crop Disease Detection, Severity Assessment & Smart Advisory System"))
        self.ln(16)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("helvetica", "I", 8)
        self.set_text_color(100, 115, 102)
        self.cell(
            0,
            8,
            sanitize_pdf_text(
                f"Generated for academic & advisory decision support | Page {self.page_no()}"
            ),
            align="C",
        )


def _add_section_heading(pdf: _ReportPDF, title: str) -> None:
    """Render a styled section header bar."""
    pdf.ln(3)
    pdf.set_fill_color(235, 242, 230)
    pdf.set_text_color(28, 43, 30)
    pdf.set_font("helvetica", "B", 11)
    pdf.cell(0, 8, sanitize_pdf_text(f"  {title}"), fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)


def _add_bullet_list(pdf: _ReportPDF, items: list[str], fallback: str) -> None:
    """Render sanitized bullet items cleanly with wrapping."""
    pdf.set_font("helvetica", "", 10)
    pdf.set_text_color(35, 48, 37)
    clean_items = [sanitize_pdf_text(item) for item in (items or []) if sanitize_pdf_text(item)]
    if not clean_items:
        clean_items = [sanitize_pdf_text(fallback)]

    for item in clean_items:
        pdf.set_x(14)
        pdf.multi_cell(0, 6, f"- {item}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)


def generate_pdf_report(
    diagnosis: dict[str, Any],
    severity: SeverityMetrics,
) -> bytes:
    """Create a complete downloadable PDF report as immutable bytes."""
    pdf = _ReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    # Timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    pdf.set_font("helvetica", "", 9)
    pdf.set_text_color(90, 105, 92)
    pdf.cell(0, 6, sanitize_pdf_text(f"Report Generated: {timestamp}"), new_x="LMARGIN", new_y="NEXT")

    # Summary Metrics Table
    _add_section_heading(pdf, "1. Diagnostic & Severity Summary")

    rows = [
        ("Crop Identified", diagnosis.get("crop_name", "Unknown")),
        ("Detected Condition", diagnosis.get("disease_name", "Unknown")),
        ("Pathogen Type", diagnosis.get("pathogen_type", "None")),
        (
            "AI Confidence",
            f"{diagnosis.get('confidence_label', 'N/A')} ({diagnosis.get('confidence_score', 0)}%)",
        ),
        ("Severity Classification", severity.severity_level),
        ("Infected Leaf Area", f"{severity.infected_pct:.2f}%"),
        ("Healthy Leaf Area", f"{severity.healthy_pct:.2f}%"),
    ]

    for label, value in rows:
        pdf.set_x(12)
        pdf.set_font("helvetica", "B", 10)
        pdf.set_fill_color(247, 249, 245)
        pdf.set_text_color(28, 43, 30)
        pdf.cell(62, 7, sanitize_pdf_text(label), border=1, fill=True)
        pdf.set_font("helvetica", "", 10)
        pdf.cell(124, 7, sanitize_pdf_text(value), border=1, new_x="LMARGIN", new_y="NEXT")

    # Observed Symptoms
    _add_section_heading(pdf, "2. Observed Visual Symptoms")
    _add_bullet_list(
        pdf,
        diagnosis.get("visual_symptoms", []),
        "No abnormal symptoms recorded.",
    )

    # Smart Advisory Plan
    _add_section_heading(pdf, "3. Immediate Action Steps")
    _add_bullet_list(
        pdf,
        diagnosis.get("immediate_actions", []),
        "Continue routine crop monitoring and irrigation management.",
    )

    _add_section_heading(pdf, "4. Organic & Eco-Friendly Remedies")
    _add_bullet_list(
        pdf,
        diagnosis.get("organic_remedies", []),
        "Maintain soil organic matter and beneficial microbial balance.",
    )

    _add_section_heading(pdf, "5. Chemical Treatment Options & Safety Warning")
    _add_bullet_list(
        pdf,
        diagnosis.get("chemical_treatments", []),
        "No chemical treatment required at this time.",
    )

    safety_note = sanitize_pdf_text(diagnosis.get("chemical_safety_warning", ""))
    if safety_note:
        pdf.set_x(12)
        pdf.set_fill_color(255, 243, 205)
        pdf.set_text_color(102, 77, 3)
        pdf.set_font("helvetica", "B", 9)
        pdf.multi_cell(186, 6, f"SAFETY WARNING: {safety_note}", border=1, fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    _add_section_heading(pdf, "6. Future Prevention Tips")
    _add_bullet_list(
        pdf,
        diagnosis.get("prevention_tips", []),
        "Practice crop rotation and inspect leaves regularly.",
    )

    return bytes(pdf.output())
