# AI-Based Crop Disease Detection, Severity Assessment & Smart Advisory System

A research-grade, single-file **3rd-Year BSc Data Science & AI** web application combining **Google Gemini 2.5 Flash Vision** (`google-genai`), **3-Stage Explainable AI (XAI) HSV Computer Vision** (`Pillow` + `NumPy`, OpenCV-free), **Context-Aware Disease Spread Risk Scoring**, **Field History Analytics** (`Pandas` + `Plotly` + CSV), and **Exportable Clinical PDF Reports** (`fpdf2`).

---

## Key Capabilities

1. **3-Stage Computer Vision & XAI Pipeline (OpenCV-Free)**:
   - Converts RGB images to HSV color space using pure vectorized NumPy.
   - Displays **3 images side-by-side**:
     1. **Original Leaf / Crop Image**
     2. **Binary Lesion Mask** (isolating diseased vs. healthy tissue)
     3. **Severity Heatmap Overlay** (semi-transparent Red/Yellow/Green infection hotspots)
   - Interactive **Plotly Severity Gauge** (`Healthy` 0–5%, `Mild` 5–20%, `Moderate` 20–50%, `Severe` >50%) and **Leaf Pixel Composition Donut Chart** (`Healthy Green %`, `Chlorosis/Yellowing %`, `Necrosis/Browning %`).

2. **Context-Aware Risk & Multilingual Advisory**:
   - Captures **Crop Growth Stage** (`Seedling`, `Vegetative`, `Flowering`, `Fruiting`), **Recent Weather** (`Dry & Sunny`, `Warm & Humid`, `Heavy Rain/Wet`, `Cool & Damp`), and **Output Language** (`English`, `Hindi`, `Marathi`).
   - Computes a **Disease Spread Risk Score** (`Low`, `Moderate`, `High`, `Critical`) combining Severity %, Weather × Pathogen dynamics, and Growth Stage vulnerability.

3. **4-Tab Research Dashboard**:
   - **Tab 1 — Disease Diagnosis & Severity:** Upload JPG/PNG/WEBP or test 3 built-in synthetic leaf presets (`Healthy Leaf`, `Early Blight`, `Severe Rust`), plant validation guardrail, 3-stage XAI visuals, Plotly charts, and 4-pillar Smart Advisory.
   - **Tab 2 — Field History & Analytics:** Session scan log with KPIs (`Total Scans`, `Average Severity`, `Top Pathogen`, `High/Critical Alerts`), Plotly trend & pathogen distribution charts, and **Download Scan History (CSV)**.
   - **Tab 3 — Exportable PDF Report:** One-click `fpdf2` A4 report embedding the Original + Severity Heatmap Overlay images, summary metrics, spread risk, and Latin-1 sanitized treatment plan (with clean English PDF support even when UI language is Hindi or Marathi).
   - **Tab 4 — Architecture & Methodology:** Viva-ready explanation of the HSV math, XAI visuals, Spread Risk heuristic, and system pipeline.

---

## Simple Flat Structure (Easy Direct GitHub Upload)

All Python code lives cleanly in **`app.py`**—no `src/` subfolder required:

```text
├── app.py               # Complete Streamlit application (AI + XAI CV + Charts + PDF)
├── requirements.txt     # Cloud-safe pure/wheel packages (no C++ builds)
└── README.md            # Setup & free Streamlit Community Cloud guide
```

*(Optional hidden templates `.streamlit/config.toml`, `.streamlit/secrets.toml.example`, `.env.example`, and `.gitignore` are also included if you push via Git.)*

---

## Deploy for FREE on Streamlit Community Cloud (Zero Local Setup)

### Step 1: Get a Free Google Gemini API Key
1. Open [Google AI Studio](https://aistudio.google.com/apikey) and sign in with Google.
2. Click **Create API Key** and copy the key (`AIza...`).

### Step 2: Upload Directly to GitHub
1. Create a **Public** repository on [GitHub](https://github.com/) (e.g., `crop-disease-xai-advisory`).
2. Click **uploading an existing file** and drag **`app.py`**, **`requirements.txt`**, and **`README.md`** straight into the repository, then click **Commit changes**.

### Step 3: Deploy on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Click **Create app**, select your repository, branch `main`, and main file path `app.py`.
3. Open **Advanced settings → Secrets** and add:
   ```toml
   GEMINI_API_KEY = "AIzaYourActualKeyHere"
   ```
4. Click **Deploy!** Your live app URL will be ready in ~1–2 minutes.

*(Backup option: You can also paste your Gemini API key anytime into the sidebar input box inside the running app.)*
