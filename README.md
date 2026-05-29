# MEDCOPILOT — AI Cashless Pre-Authorisation

An AI-powered cashless pre-authorisation platform designed to streamline insurance claim workflows for Indian hospitals. It uses LLMs (Llama 70B via OpenRouter) and NLP to analyze hospital documents, extract vital information, and evaluate approval probabilities against TPA rules in real time.

## 🚀 Key Features
- **OCR & NLP Pipeline**: Extracts data from medical documents (PDFs, Images) including diagnosis, procedure names, estimated costs, and required documents using libraries like `pdfplumber` and `pytesseract`.
- **AI Auditor Engine**: Employs Llama-3.3-70B to evaluate cases against standard TPA rules and output an approval probability, risk assessment, and reasoning.
- **Rule-based Fallback**: Deterministic evaluation logic if the ML model is unreachable.
- **Glassmorphism UI**: A beautiful, modern, dark-themed responsive interface.

## 🏢 Three Distinct Dashboards

### 1. Staff Dashboard (Hospital Desk Staff)
**URL**: `/staff` (Login: `staff` / `staff123`)
**Purpose**: Patient onboarding and document ingestion.
- **Actions**:
  - Create new patient cases.
  - Upload necessary medical documents (Prescriptions, Lab Reports, Hospital Estimates).
  - Preview real-time OCR extraction results and AI confidence scores.
  - Submit the compiled case directly to the TPA.

### 2. TPA Review Dashboard (Third Party Administrator)
**URL**: `/tpa` (Login: `tpa` / `tpa123`)
**Purpose**: AI-assisted claim review and decision-making.
- **Actions**:
  - View incoming cases with deep AI risk analysis.
  - Check completeness of required documentation and fraud risks.
  - Review automated summaries highlighting policy limits vs. claimed costs.
  - Make final decisions: **Approve**, **Reject**, **Escalate**, or **Request Docs**.

### 3. Admin Dashboard (System Administrator)
**URL**: `/admin` (Login: `admin` / `admin123`)
**Purpose**: High-level system analytics and monitoring.
- **Actions**:
  - Track overall approval rates, pending claims, and total processed values.
  - Monitor OCR accuracy and AI scoring averages over time.
  - Breakdowns by Hospital and Insurance Provider to identify bottlenecks.
  - View real-time system health and an immutable audit log of all decisions.

## 💻 Tech Stack
- **Backend**: Flask, Python 3
- **Machine Learning / AI**: Llama-3.3-70b-instruct via OpenRouter API
- **OCR/NLP**: PyPDF2, pdfplumber, pytesseract, regular expressions
- **Frontend**: HTML5, Vanilla JS, Tailwind CSS via CDN, Lucide Icons

## 🛠 Setup & Run
1. Ensure Python 3.9+ is installed.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   python app.py
   ```
4. Access the web interface at [http://127.0.0.1:5000](http://127.0.0.1:5000).
