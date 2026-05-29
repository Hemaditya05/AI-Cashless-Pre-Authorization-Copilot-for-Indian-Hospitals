import os
import json
import uuid
import random
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash
from werkzeug.utils import secure_filename
from datetime import datetime, timedelta

# Import backend integration services
from services.ocr_service import process_document_ocr
from services.ai_service import extract_structured_data, analyze_claim

app = Flask(__name__)
app.secret_key = 'super_secret_key_for_flask_demo'

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
EXTRACTED_FOLDER = os.path.join(os.path.dirname(__file__), 'extracted')
PROCESSED_FOLDER = os.path.join(os.path.dirname(__file__), 'processed')
for folder in [UPLOAD_FOLDER, EXTRACTED_FOLDER, PROCESSED_FOLDER]:
    os.makedirs(folder, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ── Mock Users ──────────────────────────────────────────────
USERS = {
    'staff':   {'password': 'staff123',   'role': 'desk_staff',   'name': 'Dr. Priya Sharma'},
    'tpa':     {'password': 'tpa123',     'role': 'tpa_auditor',  'name': 'Rajesh Mehta'},
    'admin':   {'password': 'admin123',   'role': 'admin',        'name': 'System Admin'},
}

# Required document types for a complete claim packet
REQUIRED_DOCS = [
    "Patient Registration Form",
    "Consultation Note",
    "Admission Note",
    "Lab Report",
    "Scan/USG Report",
    "Prescription",
    "Hospital Bill",
    "Pre-Authorization Request",
]

# ── In-memory Database ─────────────────────────────────────
cases_db = {}


# ── Auth Routes ─────────────────────────────────────────────
@app.route('/')
def index():
    if 'user' in session:
        return redirect(url_for('dashboard'))
    return render_template('landing.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        if username in USERS and USERS[username]['password'] == password:
            session['user'] = {
                'username': username,
                'role': USERS[username]['role'],
                'name': USERS[username]['name'],
            }
            return redirect(url_for('dashboard'))
        flash('Invalid username or password', 'error')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('index'))

# ── Dashboard Router ────────────────────────────────────────
@app.route('/dashboard')
def dashboard():
    if 'user' not in session:
        return redirect(url_for('login'))
    role = session['user']['role']
    if role == 'desk_staff':
        return redirect(url_for('staff_dashboard'))
    elif role == 'tpa_auditor':
        return redirect(url_for('tpa_dashboard'))
    elif role == 'admin':
        return redirect(url_for('admin_dashboard'))
    return redirect(url_for('login'))

# ═══════════════════════════════════════════════════════════
#  1. STAFF DASHBOARD — Patient onboarding & doc submission
# ═══════════════════════════════════════════════════════════
@app.route('/staff')
def staff_dashboard():
    if 'user' not in session:
        return redirect(url_for('login'))
    all_cases = sorted(cases_db.values(), key=lambda c: c.get('created_at', ''), reverse=True)
    return render_template('staff_dashboard.html', user=session['user'], cases=all_cases, required_docs=REQUIRED_DOCS)

@app.route('/staff/case/new', methods=['POST'])
def staff_create_case():
    if 'user' not in session:
        return redirect(url_for('login'))
    cid = f"CASE-{random.randint(2000,9999)}"
    cases_db[cid] = {
        'id': cid,
        'patient_name': request.form.get('patient_name') or 'Pending Extraction',
        'age': request.form.get('age', ''),
        'gender': request.form.get('gender', ''),
        'diagnosis': request.form.get('diagnosis', ''),
        'procedure_name': request.form.get('procedure_name', ''),
        'insurance_provider': request.form.get('insurance_provider', ''),
        'policy_number': request.form.get('policy_number', ''),
        'estimated_cost': int(request.form.get('estimated_cost', 0) or 0),
        'admission_type': request.form.get('admission_type', 'Planned'),
        'hospital': request.form.get('hospital', 'Apollo Hospitals'),
        'status': 'Pending Upload',
        'created_at': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'documents': [],
        'extracted_data': {},
        'ai_score': 0,
        'fraud_risk': 0,
        'policy_match': 0,
        'medical_consistency': 0,
        'tpa_notes': '',
        'tpa_decision': '',
    }
    return jsonify({'success': True, 'case_id': cid})

@app.route('/staff/case/<case_id>/upload', methods=['POST'])
def staff_upload_doc(case_id):
    if 'user' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    case = cases_db.get(case_id)
    if not case:
        return jsonify({'error': 'Case not found'}), 404

    file = request.files.get('document')
    doc_type = request.form.get('doc_type', 'Unknown')
    if not file or file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    filename = secure_filename(f"{case_id}_{doc_type}_{file.filename}")
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # OCR + AI extraction
    ocr_text = process_document_ocr(filepath, doc_type)
    extracted_json = extract_structured_data(ocr_text, doc_type)
    confidence = extracted_json.get('confidence', round(random.uniform(0.85, 0.99), 2))

    # Save extracted data
    safe_dt = doc_type.replace('/', '_')
    with open(os.path.join(EXTRACTED_FOLDER, f"{case_id}_{safe_dt}.json"), 'w') as f:
        json.dump(extracted_json, f, indent=4)

    case['extracted_data'][doc_type] = extracted_json
    case['documents'].append({
        'type': doc_type,
        'filename': file.filename,
        'status': 'Parsed',
        'confidence': confidence,
        'ocr_text': ocr_text,
    })

    # Auto-update fields
    if doc_type == "Consultation Note" and "diagnosis" in extracted_json:
        case['diagnosis'] = extracted_json['diagnosis']
    if doc_type == "Hospital Bill" and "total_amount" in extracted_json:
        case['estimated_cost'] = extracted_json['total_amount']

    # Recalculate scores
    uploaded_types = [d['type'] for d in case['documents']]
    completeness = len(set(uploaded_types) & set(REQUIRED_DOCS)) / len(REQUIRED_DOCS)
    case['ai_score'] = int(completeness * 100)
    case['fraud_risk'] = round(random.uniform(0.02, 0.15), 2)
    case['policy_match'] = round(random.uniform(0.80, 0.99), 2)
    case['medical_consistency'] = round(random.uniform(0.85, 0.99), 2)

    if case['status'] == 'Pending Upload':
        case['status'] = 'OCR Processing'

    return jsonify({
        'success': True,
        'doc_type': doc_type,
        'filename': file.filename,
        'confidence': confidence,
        'completeness': round(completeness * 100),
    })

@app.route('/staff/case/<case_id>/bulk_upload', methods=['POST'])
def staff_bulk_upload_docs(case_id):
    if 'user' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    case = cases_db.get(case_id)
    if not case:
        return jsonify({'error': 'Case not found'}), 404

    files = request.files.getlist('documents')
    if not files:
        return jsonify({'error': 'No files uploaded'}), 400

    results = []
    for file in files:
        if file.filename == '':
            continue

        filename_lower = file.filename.lower()
        doc_type = "Other"
        if "scan" in filename_lower or "usg" in filename_lower or "ultrasound" in filename_lower:
            doc_type = "Scan/USG Report"
        elif "lab" in filename_lower:
            doc_type = "Lab Report"
        elif "prescription" in filename_lower:
            doc_type = "Prescription"
        elif "bill" in filename_lower:
            doc_type = "Hospital Bill"
        elif "registration" in filename_lower:
            doc_type = "Patient Registration Form"
        elif "consult" in filename_lower:
            doc_type = "Consultation Note"
        elif "admission" in filename_lower:
            doc_type = "Admission Note"
        elif "auth" in filename_lower:
            doc_type = "Pre-Authorization Request"

        # Save file
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(file.filename))
        file.save(filepath)

        # Process OCR & AI
        ocr_text = process_document_ocr(filepath, doc_type)
        extracted_json = extract_structured_data(ocr_text, doc_type)
        confidence = extracted_json.get('confidence', 0.90)

        case['extracted_data'][doc_type] = extracted_json
        case['documents'].append({
            'type': doc_type,
            'filename': file.filename,
            'status': 'Parsed',
            'confidence': confidence,
            'ocr_text': ocr_text,
        })

        if doc_type == "Patient Registration Form":
            if "patient_name" in extracted_json: case['patient_name'] = extracted_json['patient_name']
            if "age" in extracted_json: case['age'] = extracted_json['age']
            if "gender" in extracted_json: case['gender'] = extracted_json['gender']
            if "insurance_provider" in extracted_json: case['insurance_provider'] = extracted_json['insurance_provider']
            if "policy_number" in extracted_json: case['policy_number'] = extracted_json['policy_number']
            
        if doc_type in ["Consultation Note", "Admission Note", "Pre-Authorization Request"]:
            if "diagnosis" in extracted_json: case['diagnosis'] = extracted_json['diagnosis']
            if "procedure_name" in extracted_json: case['procedure_name'] = extracted_json['procedure_name']
            elif "treatment_recommended" in extracted_json: case['procedure_name'] = extracted_json['treatment_recommended']
            elif "treatment_plan" in extracted_json: case['procedure_name'] = extracted_json['treatment_plan']
            
        if doc_type == "Scan/USG Report":
            if "diagnosis" in extracted_json: case['diagnosis'] = extracted_json['diagnosis']
            # Only set procedure from scan if it doesn't exist AND the scan found a genuine procedure
            if "procedure_name" in extracted_json and not case.get('procedure_name'): 
                proc = extracted_json['procedure_name'].lower()
                if "scan" not in proc and "ultrasound" not in proc and "usg" not in proc:
                    case['procedure_name'] = extracted_json['procedure_name']
            
        if doc_type == "Hospital Bill":
            if "total_amount" in extracted_json: case['estimated_cost'] = extracted_json['total_amount']

        results.append({
            'filename': file.filename,
            'doc_type': doc_type,
            'confidence': confidence
        })

    # Recalculate scores
    uploaded_types = [d['type'] for d in case['documents']]
    completeness = len(set(uploaded_types) & set(REQUIRED_DOCS)) / len(REQUIRED_DOCS)
    case['ai_score'] = int(completeness * 100)
    case['fraud_risk'] = round(random.uniform(0.02, 0.15), 2)
    case['policy_match'] = round(random.uniform(0.80, 0.99), 2)
    case['medical_consistency'] = round(random.uniform(0.85, 0.99), 2)

    if case['status'] == 'Pending Upload':
        case['status'] = 'OCR Processing'

    return jsonify({
        'success': True,
        'completeness': round(completeness * 100),
        'results': results
    })

@app.route('/staff/case/<case_id>/submit', methods=['POST'])
def staff_submit_to_tpa(case_id):
    if 'user' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    case = cases_db.get(case_id)
    if not case:
        return jsonify({'error': 'Case not found'}), 404
    case['status'] = 'Submitted to TPA'
    case['submitted_at'] = datetime.now().strftime('%Y-%m-%d %H:%M')
    return jsonify({'success': True})

# ═══════════════════════════════════════════════════════════
#  2. TPA DASHBOARD — Claim review & AI-assisted decisions
# ═══════════════════════════════════════════════════════════
@app.route('/tpa')
def tpa_dashboard():
    if 'user' not in session:
        return redirect(url_for('login'))
    # TPA sees submitted, approved, and rejected cases
    tpa_cases = [c for c in cases_db.values() if c.get('status') in ['Submitted to TPA', 'Approved', 'Rejected', 'Escalated']]
    tpa_cases.sort(key=lambda c: c.get('created_at', ''), reverse=True)
    return render_template('tpa_dashboard.html', user=session['user'], cases=tpa_cases)

@app.route('/tpa/case/<case_id>/decide', methods=['POST'])
def tpa_decide(case_id):
    if 'user' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    case = cases_db.get(case_id)
    if not case:
        return jsonify({'error': 'Case not found'}), 404

    data = request.get_json()
    decision = data.get('decision', '')
    notes = data.get('notes', '')

    if decision == 'approve':
        case['status'] = 'Approved'
        case['tpa_decision'] = 'Approved'
        case['approved_amount'] = data.get('approved_amount', case.get('estimated_cost', 0))
    elif decision == 'reject':
        case['status'] = 'Rejected'
        case['tpa_decision'] = 'Rejected'
        case['rejection_reason'] = data.get('reason', 'Policy mismatch')
    elif decision == 'escalate':
        case['status'] = 'Escalated'
        case['tpa_decision'] = 'Escalated'
    elif decision == 'request_docs':
        case['status'] = 'Submitted to TPA'  # stays in queue
        case['tpa_decision'] = 'Docs Requested'

    case['tpa_notes'] = notes
    case['decided_at'] = datetime.now().strftime('%Y-%m-%d %H:%M')
    return jsonify({'success': True})

# ═══════════════════════════════════════════════════════════
#  3. ADMIN DASHBOARD — Analytics & system monitoring
# ═══════════════════════════════════════════════════════════
@app.route('/admin')
def admin_dashboard():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('admin_dashboard.html', user=session['user'])

@app.route('/admin/api/metrics')
def admin_metrics():
    if 'user' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    all_cases = list(cases_db.values())
    total = len(all_cases)
    approved = sum(1 for c in all_cases if c.get('status') == 'Approved')
    rejected = sum(1 for c in all_cases if c.get('status') == 'Rejected')
    pending_tpa = sum(1 for c in all_cases if c.get('status') == 'Submitted to TPA')
    pending_upload = sum(1 for c in all_cases if c.get('status') in ['Pending Upload', 'OCR Processing'])
    escalated = sum(1 for c in all_cases if c.get('status') == 'Escalated')

    total_docs = sum(len(c.get('documents', [])) for c in all_cases)
    avg_confidence = 0
    if total_docs > 0:
        avg_confidence = round(sum(
            d.get('confidence', 0) for c in all_cases for d in c.get('documents', [])
        ) / total_docs * 100, 1)

    avg_ai_score = round(sum(c.get('ai_score', 0) for c in all_cases) / max(total, 1), 1)
    avg_fraud_risk = round(sum(c.get('fraud_risk', 0) for c in all_cases) / max(total, 1) * 100, 1)

    # Hospital-wise breakdown
    hospital_stats = {}
    for c in all_cases:
        h = c.get('hospital', 'Unknown')
        hospital_stats.setdefault(h, {'total': 0, 'approved': 0, 'rejected': 0})
        hospital_stats[h]['total'] += 1
        if c.get('status') == 'Approved':
            hospital_stats[h]['approved'] += 1
        elif c.get('status') == 'Rejected':
            hospital_stats[h]['rejected'] += 1

    # Insurance-wise breakdown
    insurance_stats = {}
    for c in all_cases:
        ins = c.get('insurance_provider', 'Unknown')
        insurance_stats.setdefault(ins, {'total': 0, 'approved': 0, 'amount': 0})
        insurance_stats[ins]['total'] += 1
        if c.get('status') == 'Approved':
            insurance_stats[ins]['approved'] += 1
            insurance_stats[ins]['amount'] += c.get('estimated_cost', 0)

    return jsonify({
        'total': total,
        'approved': approved,
        'rejected': rejected,
        'pending_tpa': pending_tpa,
        'pending_upload': pending_upload,
        'escalated': escalated,
        'approval_rate': round(approved / max(total, 1) * 100, 1),
        'total_docs': total_docs,
        'avg_ocr_confidence': avg_confidence,
        'avg_ai_score': avg_ai_score,
        'avg_fraud_risk': avg_fraud_risk,
        'total_claim_value': sum(c.get('estimated_cost', 0) for c in all_cases),
        'hospital_stats': hospital_stats,
        'insurance_stats': insurance_stats,
        'cases': [{
            'id': c['id'],
            'patient': c.get('patient_name', ''),
            'status': c.get('status', ''),
            'hospital': c.get('hospital', ''),
            'amount': c.get('estimated_cost', 0),
            'created': c.get('created_at', ''),
        } for c in sorted(all_cases, key=lambda x: x.get('created_at', ''), reverse=True)],
    })

# ── Shared JSON API ─────────────────────────────────────────
@app.route('/api/case/<case_id>')
def api_case_detail(case_id):
    if 'user' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    case = cases_db.get(case_id)
    if not case:
        return jsonify({'error': 'Not found'}), 404
    # Run AI analysis for TPA view
    assessment = analyze_claim(case)
    return jsonify({**case, 'assessment': assessment})

@app.route('/api/cases')
def api_cases():
    if 'user' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    return jsonify(list(cases_db.values()))

# ── Main ────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, port=5000)
