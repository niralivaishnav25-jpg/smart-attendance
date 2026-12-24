"""SmartAttendance.AI - face recognition attendance system (Flask + OpenCV + SQLite)."""
import base64
import csv
import hmac
import io
import os
import secrets
import shutil
import sqlite3
import time
from datetime import date, datetime
from functools import wraps
from pathlib import Path

import numpy as np
from flask import (Flask, Response, abort, flash, g, jsonify, redirect,
                   render_template, request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

try:
    import cv2
    FACE_READY = hasattr(cv2, "face")  # needs opencv-contrib-python
except ImportError:
    cv2 = None
    FACE_READY = False

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATASET_DIR = DATA_DIR / "faces"
DB_PATH = DATA_DIR / "attendance.db"
MODEL_PATH = DATA_DIR / "model.yml"
SECRET_PATH = DATA_DIR / ".secret_key"

FACE_SIZE = (200, 200)
MAX_SAMPLES = 40          # face photos kept per student
MIN_SAMPLES = 10          # photos needed before a student counts as "ready"
# LBPH distance: lower = better match. Raise it to be more lenient,
# lower it if the wrong people get recognised.
CONFIDENCE_LIMIT = float(os.environ.get("CONFIDENCE_LIMIT", 70))

DATA_DIR.mkdir(exist_ok=True)
DATASET_DIR.mkdir(exist_ok=True)


def load_secret_key():
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    if not SECRET_PATH.exists():
        SECRET_PATH.write_text(secrets.token_hex(32))
    return SECRET_PATH.read_text().strip()


app = Flask(__name__)
app.secret_key = load_secret_key()
app.config.update(SESSION_COOKIE_SAMESITE="Lax", MAX_CONTENT_LENGTH=4 * 1024 * 1024)

# Change these with environment variables before real use.
ADMIN_USER = os.environ.get("ADMIN_USERNAME", "admin")
ADMIN_HASH = generate_password_hash(os.environ.get("ADMIN_PASSWORD", "admin123"))

# --------------------------------------------------------------------------
# Database
# --------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    roll_no    TEXT NOT NULL UNIQUE,
    name       TEXT NOT NULL,
    course     TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attendance (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    date       TEXT NOT NULL,
    time       TEXT NOT NULL,
    UNIQUE (student_id, date)
);
"""


def init_db():
    with sqlite3.connect(DB_PATH) as db:
        db.executescript(SCHEMA)


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()


init_db()

# --------------------------------------------------------------------------
# Security helpers: CSRF, admin check, login throttle
# --------------------------------------------------------------------------


def csrf_token():
    if "csrf" not in session:
        session["csrf"] = secrets.token_hex(16)
    return session["csrf"]


app.jinja_env.globals["csrf_token"] = csrf_token


@app.before_request
def check_csrf():
    if request.method != "POST":
        return None
    sent = request.form.get("csrf_token") or request.headers.get("X-CSRFToken") or ""
    expected = session.get("csrf", "")
    if not expected or not hmac.compare_digest(sent.encode(), expected.encode()):
        if request.path.startswith("/api/"):
            return jsonify(error="Your session expired. Reload the page and try again."), 400
        abort(400)
    return None


@app.errorhandler(400)
def bad_request(_e):
    return ("Your session expired or the request was invalid. "
            "Go back, reload the page and try again."), 400


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "admin" not in session:
            if request.path.startswith("/api/"):
                return jsonify(error="Admin login required."), 401
            flash("Log in as admin to continue.", "error")
            return redirect(url_for("admin"))
        return view(*args, **kwargs)
    return wrapped


FAILED_LOGINS = {}  # ip -> (count, time of last failure)
MAX_FAILS, LOCK_SECONDS = 5, 300


def locked_out(ip):
    count, last = FAILED_LOGINS.get(ip, (0, 0))
    if count and time.time() - last > LOCK_SECONDS:
        FAILED_LOGINS.pop(ip, None)
        return False
    return count >= MAX_FAILS


# --------------------------------------------------------------------------
# Face recognition helpers (OpenCV Haar detector + LBPH recognizer)
# --------------------------------------------------------------------------
_detector = None
_recognizer = None


def detector():
    global _detector
    if _detector is None:
        path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        _detector = cv2.CascadeClassifier(str(path))
        if _detector.empty():
            raise RuntimeError("Face detector file not found. Install opencv-contrib-python<5.")
    return _detector


def decode_image(data_url):
    """Browser data URL -> grayscale numpy image (or None)."""
    try:
        encoded = data_url.split(",", 1)[1] if "," in data_url else data_url
        buf = np.frombuffer(base64.b64decode(encoded), np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None


def find_faces(gray):
    """Returns (face boxes, contrast-normalised image). Same pipeline is used
    for training and recognition so the results stay comparable."""
    gray = cv2.equalizeHist(gray)
    boxes = detector().detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
    return [tuple(int(v) for v in b) for b in boxes], gray


def face_crop(gray, box):
    x, y, w, h = box
    return cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE)


def sample_count(student_id):
    folder = DATASET_DIR / str(student_id)
    return len(list(folder.glob("*.jpg"))) if folder.is_dir() else 0


def train_model():
    """Rebuild the recognizer from every saved face photo. Returns photo count."""
    global _recognizer
    faces, labels = [], []
    for folder in DATASET_DIR.iterdir():
        if folder.is_dir() and folder.name.isdigit():
            for photo in folder.glob("*.jpg"):
                img = cv2.imread(str(photo), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    faces.append(img)
                    labels.append(int(folder.name))
    _recognizer = None
    if not faces:
        MODEL_PATH.unlink(missing_ok=True)
        return 0
    rec = cv2.face.LBPHFaceRecognizer_create()
    rec.train(faces, np.array(labels))
    rec.write(str(MODEL_PATH))
    _recognizer = rec
    return len(faces)


def get_recognizer():
    global _recognizer
    if _recognizer is None and MODEL_PATH.exists():
        rec = cv2.face.LBPHFaceRecognizer_create()
        rec.read(str(MODEL_PATH))
        _recognizer = rec
    return _recognizer


# --------------------------------------------------------------------------
# Public pages
# --------------------------------------------------------------------------
@app.get("/")
def home():
    return render_template("index.html")


@app.get("/admin")
def admin():
    if "admin" in session:
        return redirect(url_for("dashboard"))
    return render_template("admin.html")


@app.post("/login")
def login():
    ip = request.remote_addr or "unknown"
    if locked_out(ip):
        flash("Too many failed attempts. Try again in a few minutes.", "error")
        return redirect(url_for("admin"))

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    user_ok = hmac.compare_digest(username.encode(), ADMIN_USER.encode())
    if check_password_hash(ADMIN_HASH, password) and user_ok:
        FAILED_LOGINS.pop(ip, None)
        session.clear()
        session["admin"] = username
        return redirect(url_for("dashboard"))

    count, _ = FAILED_LOGINS.get(ip, (0, 0))
    FAILED_LOGINS[ip] = (count + 1, time.time())
    flash("Wrong username or password.", "error")
    return redirect(url_for("admin"))


@app.post("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))


@app.get("/attendance")
def attendance():
    """Kiosk page. Open to everyone so students can check in themselves."""
    return render_template("attendance.html", face_ready=FACE_READY)


@app.post("/api/recognize")
def recognize():
    if not FACE_READY:
        return jsonify(error="Face recognition is not installed on the server."), 503
    gray = decode_image((request.get_json(silent=True) or {}).get("image", ""))
    if gray is None:
        return jsonify(error="The camera image could not be read."), 400
    rec = get_recognizer()
    if rec is None:
        return jsonify(error="No students are trained yet. An admin must register faces first."), 409

    boxes, equalised = find_faces(gray)
    db = get_db()
    today = date.today().isoformat()
    now = datetime.now().strftime("%H:%M:%S")
    results = []
    for box in boxes[:5]:
        label, distance = rec.predict(face_crop(equalised, box))
        student = None
        if distance < CONFIDENCE_LIMIT:
            student = db.execute("SELECT * FROM students WHERE id = ?", (label,)).fetchone()
        if student is None:
            results.append({"status": "unknown"})
            continue
        cur = db.execute(
            "INSERT OR IGNORE INTO attendance (student_id, date, time) VALUES (?, ?, ?)",
            (student["id"], today, now))
        marked_at = now
        if cur.rowcount == 0:
            row = db.execute("SELECT time FROM attendance WHERE student_id = ? AND date = ?",
                             (student["id"], today)).fetchone()
            marked_at = row["time"] if row else now
        results.append({"status": "marked" if cur.rowcount else "already",
                        "name": student["name"], "roll_no": student["roll_no"],
                        "time": marked_at})
    db.commit()
    return jsonify(faces=len(boxes), results=results)


# --------------------------------------------------------------------------
# Admin pages
# --------------------------------------------------------------------------
@app.get("/dashboard")
@admin_required
def dashboard():
    db = get_db()
    today = date.today().isoformat()
    total = db.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    present = db.execute("SELECT COUNT(*) FROM attendance WHERE date = ?", (today,)).fetchone()[0]
    recent = db.execute(
        """SELECT s.name, s.roll_no, a.time FROM attendance a
           JOIN students s ON s.id = a.student_id
           WHERE a.date = ? ORDER BY a.time DESC LIMIT 8""", (today,)).fetchall()
    return render_template("dashboard.html", total=total, present=present,
                           absent=total - present, recent=recent, today=today,
                           face_ready=FACE_READY, trained=MODEL_PATH.exists())


@app.get("/students")
@admin_required
def students():
    rows = get_db().execute("SELECT * FROM students ORDER BY name COLLATE NOCASE").fetchall()
    items = [{**dict(r), "samples": sample_count(r["id"])} for r in rows]
    return render_template("students.html", students=items, min_samples=MIN_SAMPLES,
                           face_ready=FACE_READY, trained=MODEL_PATH.exists())


@app.post("/students/add")
@admin_required
def add_student():
    name = request.form.get("name", "").strip()[:80]
    roll_no = request.form.get("roll_no", "").strip()[:30]
    course = request.form.get("course", "").strip()[:60]
    if not name or not roll_no:
        flash("Name and roll number are required.", "error")
        return redirect(url_for("students"))
    db = get_db()
    try:
        cur = db.execute(
            "INSERT INTO students (roll_no, name, course, created_at) VALUES (?, ?, ?, ?)",
            (roll_no, name, course, datetime.now().isoformat(timespec="seconds")))
        db.commit()
    except sqlite3.IntegrityError:
        flash(f"Roll number {roll_no} is already registered.", "error")
        return redirect(url_for("students"))
    return redirect(url_for("capture", student_id=cur.lastrowid))


@app.get("/students/<int:student_id>/capture")
@admin_required
def capture(student_id):
    student = get_db().execute("SELECT * FROM students WHERE id = ?", (student_id,)).fetchone()
    if student is None:
        abort(404)
    return render_template("capture.html", student=student, face_ready=FACE_READY,
                           samples=sample_count(student_id), target=20, max_samples=MAX_SAMPLES)


@app.post("/students/<int:student_id>/delete")
@admin_required
def delete_student(student_id):
    db = get_db()
    db.execute("DELETE FROM students WHERE id = ?", (student_id,))
    db.commit()
    shutil.rmtree(DATASET_DIR / str(student_id), ignore_errors=True)
    if FACE_READY:
        train_model()
    flash("Student deleted.", "ok")
    return redirect(url_for("students"))


@app.post("/train")
@admin_required
def retrain():
    if not FACE_READY:
        flash("OpenCV face module is not installed.", "error")
    else:
        count = train_model()
        flash(f"Model trained on {count} face photos." if count
              else "No face photos found. Capture faces first.", "ok" if count else "error")
    return redirect(url_for("students"))


@app.post("/api/students/<int:student_id>/samples")
@admin_required
def save_sample(student_id):
    if not FACE_READY:
        return jsonify(error="OpenCV face module is not installed."), 503
    if get_db().execute("SELECT 1 FROM students WHERE id = ?", (student_id,)).fetchone() is None:
        return jsonify(error="Student not found."), 404
    gray = decode_image((request.get_json(silent=True) or {}).get("image", ""))
    if gray is None:
        return jsonify(error="The camera image could not be read."), 400

    folder = DATASET_DIR / str(student_id)
    folder.mkdir(exist_ok=True)
    count = sample_count(student_id)
    if count >= MAX_SAMPLES:
        return jsonify(saved=False, reason="full", count=count)

    boxes, equalised = find_faces(gray)
    if len(boxes) != 1:
        return jsonify(saved=False, reason="no_face" if not boxes else "many_faces", count=count)
    cv2.imwrite(str(folder / f"{secrets.token_hex(6)}.jpg"), face_crop(equalised, boxes[0]))
    return jsonify(saved=True, count=count + 1)


@app.post("/api/train")
@admin_required
def api_train():
    if not FACE_READY:
        return jsonify(error="OpenCV face module is not installed."), 503
    return jsonify(samples=train_model())


# --------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------
def parse_day(text):
    try:
        return date.fromisoformat(text).isoformat()
    except (TypeError, ValueError):
        return date.today().isoformat()


def report_rows(day):
    db = get_db()
    present = db.execute(
        """SELECT s.id, s.name, s.roll_no, s.course, a.time FROM attendance a
           JOIN students s ON s.id = a.student_id WHERE a.date = ? ORDER BY a.time""",
        (day,)).fetchall()
    absent = db.execute(
        """SELECT id, name, roll_no, course FROM students
           WHERE id NOT IN (SELECT student_id FROM attendance WHERE date = ?)
           ORDER BY name COLLATE NOCASE""", (day,)).fetchall()
    return present, absent


@app.get("/reports")
@admin_required
def reports():
    day = parse_day(request.args.get("date"))
    present, absent = report_rows(day)
    return render_template("reports.html", day=day, present=present, absent=absent)


@app.post("/reports/mark")
@admin_required
def manual_mark():
    """Fix attendance by hand (for when recognition misses someone)."""
    day = parse_day(request.form.get("date"))
    try:
        student_id = int(request.form.get("student_id", ""))
    except ValueError:
        abort(400)
    db = get_db()
    if request.form.get("action") == "unmark":
        db.execute("DELETE FROM attendance WHERE student_id = ? AND date = ?", (student_id, day))
    else:
        db.execute("INSERT OR IGNORE INTO attendance (student_id, date, time) VALUES (?, ?, ?)",
                   (student_id, day, datetime.now().strftime("%H:%M:%S")))
    db.commit()
    return redirect(url_for("reports", date=day))


def csv_safe(value):
    """Stop spreadsheet apps from running a name like =CMD() as a formula."""
    value = str(value)
    return "'" + value if value[:1] in ("=", "+", "-", "@") else value


@app.get("/reports/export")
@admin_required
def export_csv():
    day = parse_day(request.args.get("date"))
    present, absent = report_rows(day)
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["Date", "Roll No", "Name", "Course", "Status", "Time"])
    for r in present:
        writer.writerow([day, csv_safe(r["roll_no"]), csv_safe(r["name"]), csv_safe(r["course"]), "Present", r["time"]])
    for r in absent:
        writer.writerow([day, csv_safe(r["roll_no"]), csv_safe(r["name"]), csv_safe(r["course"]), "Absent", ""])
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=attendance_{day}.csv"})


if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
