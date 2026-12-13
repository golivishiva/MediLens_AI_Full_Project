# MediLens AI — Smart Prescription & Medical Lab Report Explainer

A full-stack educational project demonstrating authentication, per-user data isolation, document ingestion, OCR, Pydantic structured extraction, deterministic range checks, Groq-powered explanations, and persistent chat history.

## Stack
- Python + Flask
- SQLite (users, reports, extracted data, report-specific chat history)
- PyMuPDF for searchable PDF text extraction
- Tesseract OCR via pytesseract for images and scanned PDFs
- Groq API for structured extraction and plain-language chat
- Pydantic for schema validation
- Responsive HTML/CSS interface

## Run locally (Windows)
1. Install **Python 3.10+**.
2. Install Tesseract OCR for Windows and ensure `tesseract.exe` is on PATH. OCR is needed for photos/scanned PDFs. Search for the official Tesseract installer; installation is separate from Python packages.
3. Extract this ZIP.
4. Double-click `run_windows.bat`.
5. Open `http://127.0.0.1:5000`.
6. Copy `.env.example` to `.env`, add your Groq API key, and restart the app.

Alternatively:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python app.py
```

Get a Groq API key from https://console.groq.com/ and set `GROQ_API_KEY` in `.env`. The model is configurable with `GROQ_MODEL`. Provider model availability and free-tier limits can change; if the default model is unavailable, set a currently supported model in `.env`.

## What works / graceful fallback
- Individual registration and login with salted password hashing.
- Every report and chat query is scoped to the logged-in user.
- PDF text extraction works without OCR for searchable PDFs.
- Image and scanned-PDF OCR require local Tesseract installation.
- If Groq is not configured or the call fails, a conservative regex fallback attempts only a narrow tabular pattern and marks all detected values for review. It does not invent ranges.
- Python compares extracted numeric values to extracted numeric bounds. The LLM does not set the final High/Low/Within status.
- Reports and report-specific chat history persist in `data/medilens.db`.
- Users can delete their report and associated chat history.

## Medical safety and accuracy design
- This is a portfolio/demo tool, not a clinical device.
- OCR and LLM extraction can make mistakes. Always compare each extracted value with the original document.
- Reference ranges are never filled from general medical knowledge. Missing/uncertain bounds become **Needs review**.
- Range classification is deterministic and only compares a value to the reference limits extracted from that same document.
- A value marked within the printed range is not proof of health; ranges depend on the lab and clinical context.
- Chat is educational, not diagnostic or prescriptive. It must not be used to start/stop/change medicines or delay urgent care.
- The example dashboard illustration is fictional and not a clinical recommendation.

## Important limitations
- Current version focuses on lab-report rows. Handwritten prescriptions are not parsed into medication instructions. Do not use this app to interpret dosage or take medication.
- Regex fallback is intentionally limited. For dependable extraction, configure Groq and verify OCR output.
- No production security certification, encryption-at-rest, CSRF protection, rate limiting, audit logging, consent workflow, or compliance controls are included. Do not deploy publicly or upload real patient data without a security, privacy, and regulatory review.
- The development secret key must be replaced before deployment. Use HTTPS, secure cookies, CSRF protection, encrypted storage, access controls, backups, retention/deletion policies and appropriate legal review for a real service.

## Interview walkthrough
1. Register two separate users and show that each sees only their own reports.
2. Upload a searchable PDF and show extraction method.
3. Explain the flow: PDF/OCR text -> Groq JSON proposal -> Pydantic validation -> Python range check -> saved report.
4. Point out that missing numeric boundaries are not guessed and are marked for review.
5. Ask a report-specific question and show that chat history persists.
6. Explain why OCR/LLM output is not treated as ground truth.

## Project structure
```
medilens_ai/
  app.py
  requirements.txt
  .env.example
  run_windows.bat
  run_mac_linux.sh
  templates/
  static/
  data/                 # created at runtime; local DB and uploads
```
