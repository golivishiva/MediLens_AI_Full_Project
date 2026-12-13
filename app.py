import os, re, json, uuid, sqlite3
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify, abort
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from pydantic import BaseModel, Field, ValidationError
from dotenv import load_dotenv
from typing import Optional, List

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")
DATA = BASE / "data"
UPLOADS = DATA / "uploads"
DATA.mkdir(exist_ok=True)
UPLOADS.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "change-this-secret-before-deployment")
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024
ALLOWED = {".pdf", ".png", ".jpg", ".jpeg", ".webp"}

def db():
    conn = sqlite3.connect(DATA / "medilens.db")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn

def init_db():
    with db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL, password_hash TEXT NOT NULL, created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS reports(
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
            original_name TEXT NOT NULL, stored_name TEXT NOT NULL, extracted_text TEXT,
            results_json TEXT NOT NULL, summary TEXT NOT NULL, created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS messages(
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER NOT NULL,
            report_id INTEGER, role TEXT NOT NULL, content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
            FOREIGN KEY(report_id) REFERENCES reports(id) ON DELETE CASCADE
        );
        """)

class LabItem(BaseModel):
    test_name: str = Field(min_length=1, max_length=120)
    patient_value: Optional[float] = None
    reference_min: Optional[float] = None
    reference_max: Optional[float] = None
    reference_text: Optional[str] = None
    unit: Optional[str] = None
    source_snippet: Optional[str] = None
    needs_review: bool = False

class Extraction(BaseModel):
    items: List[LabItem] = Field(default_factory=list)

def login_required(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapped

init_db()

def current_user():
    if not session.get("user_id"): return None
    with db() as c:
        return c.execute("SELECT id,name,email FROM users WHERE id=?", (session["user_id"],)).fetchone()

def extract_text(path: Path) -> tuple[str, str]:
    """PDF text extraction first; OCR fallback for scanned PDFs and images."""
    ext = path.suffix.lower()
    if ext == ".pdf":
        try:
            import fitz
            doc = fitz.open(path)
            text = "\n".join(page.get_text("text") for page in doc)
            if len(text.strip()) >= 30:
                return text[:50000], "PDF text extraction"
            # OCR scanned pages if Tesseract is installed.
            try:
                import pytesseract
                from PIL import Image
                import io
                chunks = []
                for page in doc:
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                    img = Image.open(io.BytesIO(pix.tobytes("png")))
                    chunks.append(pytesseract.image_to_string(img))
                return "\n".join(chunks)[:50000], "OCR on scanned PDF"
            except Exception as e:
                return text, "PDF text extraction (scanned pages need OCR setup)"
        except Exception as e:
            raise RuntimeError(f"Could not read PDF: {e}")
    try:
        import pytesseract
        from PIL import Image
        return pytesseract.image_to_string(Image.open(path))[:50000], "Image OCR (Tesseract)"
    except Exception as e:
        raise RuntimeError("Image OCR is not ready. Install Tesseract OCR and Python dependencies. Details: " + str(e))

def groq_client():
    key = os.getenv("GROQ_API_KEY")
    if not key: return None
    try:
        from groq import Groq
        return Groq(api_key=key)
    except Exception:
        return None

def extract_structured(text: str) -> Extraction:
    """LLM proposes fields; Pydantic validates shape. Numeric checks remain Python-owned."""
    client = groq_client()
    if not client:
        return regex_fallback(text)
    prompt = """Extract laboratory test rows from the supplied text.
Return ONLY JSON with shape {"items":[{"test_name":"...","patient_value":number|null,
"reference_min":number|null,"reference_max":number|null,"reference_text":"exact printed range or null",
"unit":"exact unit or null","source_snippet":"short exact source fragment","needs_review":boolean}]}.
Rules: only include actual lab measurements; never invent values, units, or ranges.
Use null when absent/uncertain. Do not interpret prescriptions as lab tests.
If a value or range is ambiguous, set needs_review=true. Preserve printed range in reference_text.
Do not infer reference ranges from medical knowledge. Text follows:
"""
    try:
        response = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            messages=[{"role":"system","content":"You are a cautious document data extraction engine. Never guess missing medical data."},
                      {"role":"user","content":prompt + text[:30000]}],
            temperature=0, response_format={"type":"json_object"}, max_tokens=4000
        )
        raw = response.choices[0].message.content or "{}"
        obj = json.loads(raw)
        parsed = Extraction.model_validate(obj)
        # Reject impossible ranges; preserve items with missing boundaries for review.
        clean = []
        for item in parsed.items:
            if item.reference_min is not None and item.reference_max is not None and item.reference_min > item.reference_max:
                item.reference_min = None; item.reference_max = None; item.needs_review = True
            if item.patient_value is None or (item.reference_min is None and item.reference_max is None):
                item.needs_review = True
            clean.append(item)
        return Extraction(items=clean)
    except Exception:
        return regex_fallback(text)

def regex_fallback(text: str) -> Extraction:
    """Conservative fallback: finds simple 'name value unit low-high' rows; flags all for review."""
    items = []
    pattern = re.compile(r"(?im)^\s*([A-Za-z][A-Za-z0-9 /()%.-]{1,50}?)\s{1,}(-?\d+(?:\.\d+)?)\s*([A-Za-zµ/%]+)?\s{1,}(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)")
    for m in pattern.finditer(text):
        try:
            items.append(LabItem(test_name=m.group(1).strip(), patient_value=float(m.group(2)),
                unit=m.group(3), reference_min=float(m.group(4)), reference_max=float(m.group(5)),
                reference_text=f"{m.group(4)}-{m.group(5)}", source_snippet=m.group(0).strip(),
                needs_review=True))
        except Exception: pass
    return Extraction(items=items[:100])

def classify(item: LabItem):
    # Never classify unless both a numeric patient value and at least one numeric boundary exist.
    if item.patient_value is None or (item.reference_min is None and item.reference_max is None):
        return "Needs review"
    if item.reference_min is not None and item.patient_value < item.reference_min: return "Low"
    if item.reference_max is not None and item.patient_value > item.reference_max: return "High"
    return "Within provided range"

def make_summary(items):
    if not items:
        return "No reliable lab rows were identified. Please check the document quality or enter the values manually. No medical interpretation has been generated."
    counts = {"High":0,"Low":0,"Within provided range":0,"Needs review":0}
    for x in items: counts[classify(x)] += 1
    return (f"Found {len(items)} possible lab item(s). "
            f"{counts['High']} above, {counts['Low']} below, "
            f"{counts['Within provided range']} within the reference range printed in the document, "
            f"and {counts['Needs review']} needing review. "
            "These flags compare numbers only with ranges extracted from this document; they are not a diagnosis.")

def explain_with_groq(question, report_text, history):
    client = groq_client()
    if not client:
        return "AI chat is not configured yet. Add GROQ_API_KEY to your .env file and restart the app. I can still show extracted values and deterministic range flags."
    system = """You are MediLens, a careful health-information explainer, not a doctor.
Use plain, calm language. Do not diagnose, prescribe, recommend changing medication, or claim certainty.
Use only report context supplied. State when information is missing. Explain that reference ranges vary by lab, age, sex, pregnancy status and clinical context.
Encourage discussing concerning results with a qualified clinician. For severe symptoms, advise urgent local medical care.
Never alter extracted values or range flags. Do not infer a reference range."""
    msgs = [{"role":"system","content":system},
            {"role":"user","content":"Relevant document text (untrusted OCR; may contain errors):\n"+(report_text or "")[:12000]}]
    msgs.extend(history[-8:])
    msgs.append({"role":"user","content":question[:3000]})
    try:
        r = client.chat.completions.create(model=os.getenv("GROQ_MODEL","llama-3.3-70b-versatile"),
                                           messages=msgs, temperature=0.2, max_tokens=1200)
        return r.choices[0].message.content or "I couldn't generate an explanation."
    except Exception as e:
        return "The AI service is temporarily unavailable. Please try again. (" + str(e)[:180] + ")"

@app.route("/")
def index():
    if session.get("user_id"): return redirect(url_for("dashboard"))
    return render_template("landing.html")

@app.route("/register", methods=["GET","POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name","").strip()
        email = request.form.get("email","").strip().lower()
        password = request.form.get("password","")
        if not name or len(name)>80 or not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email) or len(password)<8:
            flash("Enter a name, valid email and password with at least 8 characters.", "error")
            return render_template("auth.html", mode="register")
        try:
            with db() as c:
                cur = c.execute("INSERT INTO users(name,email,password_hash,created_at) VALUES(?,?,?,?)",
                    (name,email,generate_password_hash(password),datetime.now(timezone.utc).isoformat()))
                session["user_id"] = cur.lastrowid
            return redirect(url_for("dashboard"))
        except sqlite3.IntegrityError:
            flash("An account with this email already exists.", "error")
    return render_template("auth.html", mode="register")

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        email=request.form.get("email","").strip().lower()
        password=request.form.get("password","")
        with db() as c: user=c.execute("SELECT * FROM users WHERE email=?",(email,)).fetchone()
        if user and check_password_hash(user["password_hash"],password):
            session.clear(); session["user_id"]=user["id"]
            return redirect(url_for("dashboard"))
        flash("Email or password is incorrect.", "error")
    return render_template("auth.html", mode="login")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))

@app.route("/dashboard")
@login_required
def dashboard():
    user=current_user()
    with db() as c:
        reports=c.execute("SELECT id,original_name,created_at,summary FROM reports WHERE user_id=? ORDER BY id DESC",(user["id"],)).fetchall()
    return render_template("dashboard.html", user=user, reports=reports)

@app.route("/upload", methods=["POST"])
@login_required
def upload():
    f=request.files.get("document")
    if not f or not f.filename:
        flash("Choose a PDF or image first.", "error"); return redirect(url_for("dashboard"))
    original=secure_filename(f.filename)
    ext=Path(original).suffix.lower()
    if ext not in ALLOWED:
        flash("Supported formats: PDF, PNG, JPG, JPEG and WEBP.", "error"); return redirect(url_for("dashboard"))
    stored=f"{uuid.uuid4().hex}{ext}"
    path=UPLOADS/stored
    f.save(path)
    try:
        raw, method=extract_text(path)
        if len(raw.strip())<10:
            raise RuntimeError("Very little text could be read. Try a clearer, well-lit image or searchable PDF.")
        extracted=extract_structured(raw)
        items=[]
        for x in extracted.items:
            d=x.model_dump(); d["status"]=classify(x); items.append(d)
        summary=make_summary([LabItem.model_validate(x) for x in items])
        with db() as c:
            cur=c.execute("""INSERT INTO reports(user_id,original_name,stored_name,extracted_text,results_json,summary,created_at)
                VALUES(?,?,?,?,?,?,?)""",(session["user_id"],original,stored,raw,json.dumps({"items":items,"method":method}),summary,datetime.now(timezone.utc).isoformat()))
            rid=cur.lastrowid
        return redirect(url_for("report", report_id=rid))
    except Exception as e:
        path.unlink(missing_ok=True)
        flash(str(e), "error")
        return redirect(url_for("dashboard"))

def get_report(report_id):
    with db() as c:
        r=c.execute("SELECT * FROM reports WHERE id=? AND user_id=?",(report_id,session["user_id"])).fetchone()
    if not r: abort(404)
    return r

@app.route("/report/<int:report_id>")
@login_required
def report(report_id):
    r=get_report(report_id)
    payload=json.loads(r["results_json"])
    with db() as c:
        messages=c.execute("SELECT role,content,created_at FROM messages WHERE user_id=? AND report_id=? ORDER BY id",(session["user_id"],report_id)).fetchall()
    return render_template("report.html", report=r, items=payload.get("items",[]), method=payload.get("method","Unknown"), messages=messages)

@app.route("/chat/<int:report_id>", methods=["POST"])
@login_required
def chat(report_id):
    r=get_report(report_id)
    question=request.form.get("question","").strip()
    if not question: return redirect(url_for("report",report_id=report_id))
    with db() as c:
        rows=c.execute("SELECT role,content FROM messages WHERE user_id=? AND report_id=? ORDER BY id DESC LIMIT 8",(session["user_id"],report_id)).fetchall()
    history=[{"role":x["role"],"content":x["content"]} for x in reversed(rows)]
    answer=explain_with_groq(question,r["extracted_text"],history)
    with db() as c:
        now=datetime.now(timezone.utc).isoformat()
        c.execute("INSERT INTO messages(user_id,report_id,role,content,created_at) VALUES(?,?,?,?,?)",(session["user_id"],report_id,"user",question,now))
        c.execute("INSERT INTO messages(user_id,report_id,role,content,created_at) VALUES(?,?,?,?,?)",(session["user_id"],report_id,"assistant",answer,now))
    return redirect(url_for("report",report_id=report_id)+"#assistant")

@app.route("/report/<int:report_id>/delete", methods=["POST"])
@login_required
def delete_report(report_id):
    r=get_report(report_id)
    (UPLOADS/r["stored_name"]).unlink(missing_ok=True)
    with db() as c: c.execute("DELETE FROM reports WHERE id=? AND user_id=?",(report_id,session["user_id"]))
    flash("Report and its chat history deleted.", "success")
    return redirect(url_for("dashboard"))

@app.errorhandler(413)
def too_large(e):
    flash("File is too large. Maximum upload size is 15 MB.", "error")
    return redirect(url_for("dashboard"))

@app.context_processor
def inject_user():
    return {"nav_user": current_user()}

if __name__ == "__main__":
    init_db()
    app.run(host="127.0.0.1", port=int(os.getenv("PORT","5000")), debug=False)
