# AI-Based Crop Disease Detection, Severity Assessment & Smart Advisory System

A clean, production-ready web application built for a **3rd-Year BSc Data Science & AI** project. It combines **Google Gemini Vision (`gemini-2.5-flash`)** for accurate crop pathology diagnosis with **NumPy + Pillow HSV color segmentation** for quantitative lesion severity measurement and **fpdf2** for downloadable PDF reports.

---

## Key Features

- **Any-Crop Photo Diagnosis:** Drag-and-drop JPG, PNG, or WEBP crop/leaf photos, or test instantly with **3 built-in synthetic leaf samples** (Healthy Leaf, Early Blight, Severe Leaf Rust).
- **Non-Plant Validation:** Automatically checks whether the uploaded photo is a plant/crop/leaf and displays a polite prompt if an unrelated photo is uploaded.
- **AI Disease Detection (Gemini 2.5 Flash):** Returns guaranteed structured JSON identifying:
  - Crop Name
  - Disease Name (or `Healthy`)
  - Pathogen Type (`Fungal`, `Bacterial`, `Viral`, `Pest`, `Nutrient Deficiency`, or `None`)
  - Confidence Score & Level
- **Data Science Severity Assessment (OpenCV-Free):** Uses pure vectorized **NumPy + Pillow** RGB-to-HSV conversion to segment healthy chlorophyll vs. chlorotic/necrotic/rust pixels, compute exact **Infected Area (%)**, classify severity (**Healthy: 0–5%**, **Mild: 5–20%**, **Moderate: 20–50%**, **Severe: >50%**), and render a visual lesion-mask overlay.
- **Interactive Plotly Charts:** Displays a color-coded Severity Gauge and a Healthy vs. Infected Tissue breakdown bar.
- **4-Pillar Smart Advisory System:** Actionable tabs for Immediate Action Steps, Organic Remedies, Chemical Treatments (with dosage & PPE safety warnings), and Future Prevention Tips.
- **Downloadable PDF Report:** One-click PDF export (`fpdf2`) with Latin-1 character sanitization so reports never crash on special symbols.

---

## Project Structure

```text
├── .streamlit/
│   ├── config.toml               # Earth-tone green Streamlit UI theme
│   └── secrets.toml.example      # Template for GEMINI_API_KEY
├── src/
│   ├── __init__.py
│   ├── ai_analyzer.py            # Google Gemini 2.5 Flash Vision + Pydantic JSON schema
│   ├── severity_assessment.py    # Pure NumPy + Pillow HSV leaf & lesion segmentation
│   ├── sample_generator.py       # Built-in Pillow + NumPy demo leaf generator
│   ├── charts.py                 # Plotly severity gauge & tissue breakdown charts
│   └── pdf_report.py             # fpdf2 PDF generator with Latin-1 sanitization
├── app.py                        # Main Streamlit application
├── requirements.txt              # Lightweight pure/wheel dependencies (no C++ builds)
├── .env.example                  # Local environment variable template
├── .gitignore                    # Protects .env and .streamlit/secrets.toml
└── README.md                     # Beginner-friendly deployment guide
```

---

## Step-by-Step: Deploy for FREE on Streamlit Community Cloud (Zero Local Setup!)

If Windows Smart App Control blocks local Python execution—or you simply want a live shareable link for your project viva—follow these exact steps:

### Step 1: Get a Free Google Gemini API Key
1. Go to [Google AI Studio](https://aistudio.google.com/apikey) and sign in with your Google account.
2. Click **Create API Key** and copy the key (it starts with `AIza...`).
3. Keep this key private—never paste it directly into code or upload it to GitHub.

### Step 2: Upload This Project to GitHub
1. Sign in to [GitHub](https://github.com/) and click **+** → **New repository**.
2. Name it (for example: `crop-disease-advisory-system`), keep it **Public** (required for free Streamlit Community Cloud), and click **Create repository**.
3. Upload all files and folders in this project (`app.py`, `requirements.txt`, `README.md`, `.streamlit/`, `src/`, `.gitignore`) using either:
   - **GitHub Web UI:** Click **uploading an existing file** and drag the project files/folders in, then click **Commit changes**.
   - **Or Git CLI:**
     ```bash
     git init
     git add .
     git commit -m "Initial commit: Crop Disease Detection & Smart Advisory System"
     git branch -M main
     git remote add origin https://github.com/<YOUR-USERNAME>/<YOUR-REPO>.git
     git push -u origin main
     ```

### Step 3: Deploy on Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with your **GitHub** account.
2. Click **Create app** (or **New app**).
3. Select:
   - **Repository:** `<YOUR-USERNAME>/crop-disease-advisory-system`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Before clicking Deploy (or right after under **Settings → Secrets**), click **Advanced settings**, open the **Secrets** box, and paste:
   ```toml
   GEMINI_API_KEY = "AIzaYourActualKeyHere"
   ```
5. Click **Save** and **Deploy!**
6. Within ~1–2 minutes, Streamlit Cloud will install the packages in `requirements.txt` and give you a live `https://...streamlit.app` URL ready for your presentation!

> **Backup Option:** Even if you skip Step 3.4, the app will still launch cleanly—you can paste your Gemini API key anytime into the password box in the left **Sidebar**.

---

## Alternative: Run in GitHub Codespaces (Cloud Browser IDE)

If you want to run or edit the code in a cloud Linux environment without installing anything on Windows:
1. Open your GitHub repository page in a browser.
2. Click the green **Code** button → **Codespaces** tab → **Create codespace on main**.
3. Once the terminal opens in your browser, run:
   ```bash
   pip install -r requirements.txt
   export GEMINI_API_KEY="AIzaYourActualKeyHere"
   streamlit run app.py
   ```
4. Click **Open in Browser** when Codespaces detects port `8501`.

---

## Tech Stack Summary

| Component | Package | Role |
| :--- | :--- | :--- |
| Web UI | `streamlit` | Wide layout, drag-and-drop uploader, tabs, secrets |
| Vision AI | `google-genai` | `gemini-2.5-flash` structured JSON diagnosis & advisory |
| Image & CV | `pillow`, `numpy` | OpenCV-free HSV color segmentation & lesion overlay |
| Charts | `plotly` | Interactive severity gauge & healthy/infected breakdown |
| PDF Export | `fpdf2` | Sanitized downloadable clinical diagnosis report |
| Config | `python-dotenv` | Optional `.env` loading |
