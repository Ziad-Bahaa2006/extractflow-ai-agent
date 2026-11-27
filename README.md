# ExtractFlow — AI Invoice & Order Extraction Agent

Convert unstructured **Arabic, English, and Franco-Arabic WhatsApp order messages** and **PDF/image invoices** into validated, audit-ready tables and multi-format exports.

**[Live Demo — Streamlit Community Cloud](https://your-app-url.streamlit.app)** *(replace with deployed URL)*

---

## Key Capabilities

- **WhatsApp & Chat Order Extraction:** Parses single or batch messages (`---` or blank-line separated) across Egyptian Arabic, Gulf Arabic, Franco-Arabic, and English, converting Arabic-Indic numerals (`٠-٩`) and normalizing MENA phone formats (`+20`, `+966`, `+971`).
- **PDF & Image Invoice Auditing:** Extracts header fields and line items from `PDF`, `PNG`, `JPG`, and `JPEG` documents (`<= 25 MB`) and automatically reconciles `sum(line_items)` against `subtotal` and `subtotal + tax` against `grand_total` within `0.01` tolerance.
- **Human-in-the-Loop Verification:** Interactive `st.data_editor` tables and a side-by-side Invoice Image + Line Items Inspector re-run validation and update KPIs immediately after inline edits.
- **Arabic-Safe Exports:**
  - **Formatted Excel (`.xlsx`):** Styled headers, auto-fit column widths, conditional row highlighting (`Verified`, `Needs Review`, `Math Mismatch`), and a dedicated `Line Items` sheet for invoices.
  - **Arabic-Safe CSV (`.csv`):** Toggle between `UTF-8-SIG` (Excel default) and `Windows-1256` (`cp1256` for legacy Arabic systems).
  - **Structured JSON (`.json`):** UTF-8 JSON (`ensure_ascii=False`) ready for ERP, CRM, or webhook workflows.

---

## Execution Modes: Demo Mode vs. Live AI

- **Demo Mode (Default — No API Key Required):** Runs deterministic ground-truth extraction on the 6 built-in MENA WhatsApp orders and 3 generated sample invoices (including a bilingual Arabic/English SAR invoice and an intentional `+$50.00` math mismatch), plus regex heuristics for custom pasted text and text PDFs.
- **Live AI Mode (`gemini-2.5-flash`):** Automatically activates when `GEMINI_API_KEY` is supplied via Streamlit `st.secrets`, environment variables, or the sidebar BYOK password field, using the `google-genai` SDK with **Pydantic v2 Structured Outputs** and automatic fallback to Demo Mode on API errors.

---

## Architecture

```text
extractflow-ai-agent/
├── app.py                     # Streamlit UI (sidebar, 3-tab workflow, Plotly analytics)
├── requirements.txt           # Cloud-safe dependencies for Streamlit Community Cloud
├── .streamlit/
│   └── config.toml            # maxUploadSize = 25, magicEnabled = false, slate/indigo theme
├── assets/
│   ├── style.css              # Minimal B2B SaaS styling & RTL input support
│   ├── fonts/                 # Bundled Amiri TTF fonts for Arabic + Latin PNG rendering
│   └── screenshots/           # 16:9 product showcase screenshots
├── src/
│   ├── schemas.py             # Pydantic v2 models & payment/currency normalizers
│   ├── extractor.py           # Gemini 2.5 Flash Structured Outputs + Demo Mode engine
│   ├── validator.py           # Phone normalization, missing-field checks & math auditing
│   ├── exporter.py            # Styled .xlsx, UTF-8-SIG / Windows-1256 .csv, and .json
│   └── samples.py             # 6 MENA sample orders & programmatic invoice PNG generator
└── tests/
    ├── conftest.py
    └── test_validator.py      # Pytest unit tests for normalization, auditing, and exports
```

---

## Product Screenshots

### 1. Invoice Math Auditing & Multi-Currency KPIs
![ExtractFlow Invoice Audit Overview](assets/screenshots/final_01_cover_audit.png)

### 2. Arabic, Franco & English WhatsApp Order Verification
![ExtractFlow WhatsApp Order Verification](assets/screenshots/final_02_whatsapp_orders.png)

### 3. Bilingual Arabic/English Invoice Side-by-Side Inspector
![ExtractFlow Bilingual Invoice Inspector](assets/screenshots/final_03_bilingual_invoice.png)

### 4. Visual Analytics & Arabic-Safe Multi-Format Exports
![ExtractFlow Analytics and Export](assets/screenshots/final_04_analytics_export.png)

---

## Local Setup & Testing

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Run unit tests
.\.venv\Scripts\pytest.exe -v

# 3. Launch the app (Demo Mode works out of the box; optional GEMINI_API_KEY enables Live AI)
.\.venv\Scripts\streamlit.exe run app.py
```
