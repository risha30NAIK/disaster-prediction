from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from datetime import datetime, timedelta
from pathlib import Path
import sqlite3
import os
import json
import re
import joblib
import numpy as np
import pandas as pd
from PIL import Image
import pytesseract

# ---------------------------------------------------------
# Tesseract OCR binary location
#
# pytesseract is only a Python wrapper — it calls out to the separate
# Tesseract OCR program, which must be installed on the machine itself
# (pip does NOT install it). If it's not on the system PATH, point at it
# explicitly here so image uploads work without editing Windows PATH.
#
# Override by setting an environment variable, e.g.:
#   set TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe   (Windows cmd)
#   $env:TESSERACT_CMD="C:\Program Files\Tesseract-OCR\tesseract.exe" (PowerShell)
# ---------------------------------------------------------
_tesseract_cmd = os.environ.get("TESSERACT_CMD")
if _tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = _tesseract_cmd
else:
    _default_windows_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.name == "nt" and os.path.exists(_default_windows_path):
        pytesseract.pytesseract.tesseract_cmd = _default_windows_path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "disaster_monitor.db"
MODEL_PATH = BASE_DIR / "disaster_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

FEATURES = [
    "rainfall",
    "river_level",
    "vibration",
    "temperature",
    "humidity",
]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# Averages taken from the training dataset (see generate_dataset.py /
# dataset.csv). Used only to fill in fields an uploaded photo can never
# contain (there is no camera-visible "river level" or "vibration" reading
# on a weather-app screenshot) so the existing 5-feature model can still run.
DATASET_DEFAULTS = {
    "rainfall": 99.9,
    "river_level": 5.52,
    "vibration": 2.52,
    "temperature": 32.56,
    "humidity": 65.2,
}

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get(
    "SECRET_KEY",
    "change-this-secret-key-before-deployment"
)
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=7)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB


# ---------------------------------------------------------
# Model loading
# ---------------------------------------------------------
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
except Exception as exc:
    model = None
    scaler = None
    MODEL_LOAD_ERROR = str(exc)
else:
    MODEL_LOAD_ERROR = None


# ---------------------------------------------------------
# Database
# ---------------------------------------------------------
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            prediction_type TEXT NOT NULL,
            result TEXT NOT NULL,
            status TEXT NOT NULL,
            confidence REAL,
            rows_processed INTEGER NOT NULL DEFAULT 1,
            disaster_count INTEGER NOT NULL DEFAULT 0,
            safe_count INTEGER NOT NULL DEFAULT 0,
            sensor_data TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
        """
    )
    conn.commit()
    conn.close()


init_db()


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------
def login_required(view):
    @wraps(view)
    def wrapped_view(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to open the dashboard.", "warning")
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped_view


def current_user():
    if "user_id" not in session:
        return None

    conn = get_db()
    user = conn.execute(
        "SELECT id, name, email, created_at FROM users WHERE id = ?",
        (session["user_id"],),
    ).fetchone()
    conn.close()
    return user


def model_ready():
    return model is not None and scaler is not None


def check_model():
    if not model_ready():
        raise RuntimeError(
            "The ML model could not be loaded. Keep disaster_model.pkl and "
            "scaler.pkl in the same folder as app.py."
        )


def safe_float(value):
    return round(float(value), 2)


def predict_rows(dataframe):
    """
    Predict every row in a DataFrame using the same five features and
    preprocessing used during training.
    """
    check_model()

    X = dataframe[FEATURES].astype(float).to_numpy()
    X_scaled = scaler.transform(X)
    predictions = model.predict(X_scaled).astype(int)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_scaled)
        confidences = np.max(probabilities, axis=1) * 100
    else:
        confidences = np.full(len(predictions), np.nan)

    return predictions, confidences


# ---------------------------------------------------------
# Image -> sensor values (OCR)
# ---------------------------------------------------------
def _find_percent_near(label, text):
    """Find a number-then-% value that appears near a text label."""
    match = re.search(rf"{label}[^0-9%]{{0,15}}(\d{{1,3}}(?:\.\d+)?)\s*%", text, re.IGNORECASE)
    return float(match.group(1)) if match else None


def _find_temperature(text):
    """
    Try several patterns for a Celsius reading. Weather-app screenshots
    render the degree glyph as a small icon, so OCR frequently mangles it
    (e.g. "28" and "°C" end up on separate lines). We try the clean
    pattern first and fall back to a looser one before giving up.
    """
    match = re.search(r"temperature[^0-9]{0,15}(\d{1,3})\s*°", text, re.IGNORECASE)
    if match:
        return float(match.group(1))

    match = re.search(r"(\d{1,3})\s*°\s*c\b", text, re.IGNORECASE)
    if match:
        return float(match.group(1))

    return None


def extract_sensor_values_from_image(file_storage):
    """
    Run OCR on an uploaded image and pull out whatever sensor-like values
    are visible (temperature, humidity, precipitation). Fields a photo can
    never contain (river_level, vibration) and any field OCR could not find
    confidently are filled from the training-set average.

    Returns (values, field_sources) where field_sources maps each feature
    name to one of "image", "estimated", or "default" so the caller can be
    transparent with the user about what was actually read from the photo.
    """
    try:
        image = Image.open(file_storage.stream)
        image = image.convert("RGB")
        text = pytesseract.image_to_string(image)
    except Exception as exc:
        raise ValueError(
            "Could not read that image. Tesseract OCR does not appear to be "
            "installed or found on this machine. On Windows, install it from "
            "https://github.com/UB-Mannheim/tesseract/wiki (default path: "
            "C:\\Program Files\\Tesseract-OCR\\tesseract.exe), then restart "
            f"the Flask server. ({exc})"
        )

    values = dict(DATASET_DEFAULTS)
    field_sources = {feature: "default" for feature in FEATURES}

    humidity = _find_percent_near("humidity", text)
    if humidity is not None:
        values["humidity"] = humidity
        field_sources["humidity"] = "image"

    temperature = _find_temperature(text)
    if temperature is not None:
        values["temperature"] = temperature
        field_sources["temperature"] = "image"

    # Weather apps show a "% chance of precipitation", not a millimetre
    # rainfall reading. We scale it into the model's 0-200mm rainfall
    # range as a rough proxy and label it "estimated" (not measured).
    precipitation = _find_percent_near("precipitation", text)
    if precipitation is not None:
        values["rainfall"] = round((precipitation / 100) * 200, 1)
        field_sources["rainfall"] = "estimated"

    # river_level and vibration require a physical sensor and are never
    # visible in a photo, so they always stay at the dataset default.

    if not any(source != "default" for source in field_sources.values()):
        raise ValueError(
            "Couldn't detect any sensor readings in that image (no "
            "temperature, humidity, or precipitation text found). Try a "
            "clearer photo, or use manual entry / CSV upload instead."
        )

    return values, field_sources


def describe_field_sources(field_sources):
    detected = [f for f, s in field_sources.items() if s == "image"]
    estimated = [f for f, s in field_sources.items() if s == "estimated"]
    defaulted = [f for f, s in field_sources.items() if s == "default"]

    parts = []
    if detected:
        parts.append("Read from image: " + ", ".join(detected) + ".")
    if estimated:
        parts.append("Estimated from image: " + ", ".join(estimated) + ".")
    if defaulted:
        parts.append(
            "Not visible in a photo, used dataset average: "
            + ", ".join(defaulted)
            + "."
        )
    return " ".join(parts)


def save_prediction(
    user_id,
    prediction_type,
    result,
    status,
    confidence,
    rows_processed,
    disaster_count,
    safe_count,
    sensor_data,
):
    conn = get_db()
    conn.execute(
        """
        INSERT INTO predictions (
            user_id, prediction_type, result, status, confidence,
            rows_processed, disaster_count, safe_count, sensor_data, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            prediction_type,
            result,
            status,
            confidence,
            rows_processed,
            disaster_count,
            safe_count,
            json.dumps(sensor_data),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ),
    )
    conn.commit()
    conn.close()


# ---------------------------------------------------------
# Authentication
# ---------------------------------------------------------
@app.route("/")
def home():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not email or not password:
            flash("Enter both email and password.", "danger")
            return render_template("auth.html", mode="login")

        conn = get_db()
        user = conn.execute(
            "SELECT * FROM users WHERE email = ?", (email,)
        ).fetchone()
        conn.close()

        if not user:
            flash("Account not found. Please sign up.", "danger")
            return render_template("auth.html", mode="login")

        if not check_password_hash(user["password_hash"], password):
            flash("Incorrect password. Please try again.", "danger")
            return render_template("auth.html", mode="login")

        session.clear()
        session.permanent = True
        session["user_id"] = user["id"]
        session["user_name"] = user["name"]
        flash(f"Welcome back, {user['name']}!", "success")
        return redirect(url_for("dashboard"))

    return render_template("auth.html", mode="login")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        # All fields required
        if not name or not email or not password or not confirm_password:
            flash("All fields are required.", "danger")
            return render_template("auth.html", mode="signup")

        # Email format validation
        email_pattern = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
        if not email_pattern.match(email):
            flash("Please enter a valid email address.", "danger")
            return render_template("auth.html", mode="signup")

        if len(password) < 6:
            flash("Password must contain at least 6 characters.", "danger")
            return render_template("auth.html", mode="signup")

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template("auth.html", mode="signup")

        conn = get_db()
        existing = conn.execute(
            "SELECT id FROM users WHERE email = ?", (email,)
        ).fetchone()

        if existing:
            conn.close()
            flash("An account with this email already exists. Please log in.", "danger")
            return render_template("auth.html", mode="signup")

        cursor = conn.execute(
            """
            INSERT INTO users (name, email, password_hash, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                name,
                email,
                generate_password_hash(password),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        conn.commit()
        conn.close()

        flash("Account created successfully. Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("auth.html", mode="signup")



@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "success")
    return redirect(url_for("login"))


# ---------------------------------------------------------
# Dashboard
# ---------------------------------------------------------
@app.route("/dashboard")
@login_required
def dashboard():
    user = current_user()

    conn = get_db()
    history = conn.execute(
        """
        SELECT *
        FROM predictions
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT 10
        """,
        (session["user_id"],),
    ).fetchall()
    conn.close()

    return render_template(
        "index.html",
        user=user,
        history=history,
        model_ready=model_ready(),
        model_error=MODEL_LOAD_ERROR,
        prediction=None,
    )


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    try:
        values = {}
        for feature in FEATURES:
            raw = request.form.get(feature, "").strip()
            if raw == "":
                raise ValueError(f"Please enter a value for {feature.replace('_', ' ').title()}.")
            values[feature] = float(raw)

        row = pd.DataFrame([values], columns=FEATURES)
        predictions, confidences = predict_rows(row)

        prediction = int(predictions[0])
        confidence = safe_float(confidences[0]) if not np.isnan(confidences[0]) else None

        if prediction == 1:
            result = "🚨 Disaster Alert!"
            status = "Danger"
            alert = "Immediate action required."
        else:
            result = "✅ Safe"
            status = "Safe"
            alert = "No immediate threat."

        sensor_data = {
            key: safe_float(value) for key, value in values.items()
        }

        save_prediction(
            user_id=session["user_id"],
            prediction_type="Single Sensor Prediction",
            result=result,
            status=status,
            confidence=confidence,
            rows_processed=1,
            disaster_count=prediction,
            safe_count=1 - prediction,
            sensor_data=sensor_data,
        )

        # The graph is generated by script.js from these values.
        chart_data = {
            "type": "single",
            "labels": FEATURES,
            "values": [sensor_data[f] for f in FEATURES],
            "predictions": [prediction],
            "confidence": confidence,
            "status": status,
        }

        user = current_user()
        conn = get_db()
        history = conn.execute(
            """
            SELECT *
            FROM predictions
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 10
            """,
            (session["user_id"],),
        ).fetchall()
        conn.close()

        return render_template(
            "index.html",
            user=user,
            history=history,
            model_ready=True,
            model_error=None,
            prediction={
                "result": result,
                "confidence": confidence,
                "status": status,
                "alert": alert,
                "rainfall": values["rainfall"],
                "river_level": values["river_level"],
                "vibration": values["vibration"],
                "temperature": values["temperature"],
                "humidity": values["humidity"],
            },
            chart_data=chart_data,
        )

    except Exception as exc:
        user = current_user()
        conn = get_db()
        history = conn.execute(
            """
            SELECT *
            FROM predictions
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 10
            """,
            (session["user_id"],),
        ).fetchall()
        conn.close()

        return render_template(
            "index.html",
            user=user,
            history=history,
            model_ready=model_ready(),
            model_error=MODEL_LOAD_ERROR,
            prediction=None,
            error=str(exc),
        )


# ---------------------------------------------------------
# Image upload -> OCR -> single-row prediction
# ---------------------------------------------------------
def handle_image_upload(uploaded_file):
    values, field_sources = extract_sensor_values_from_image(uploaded_file)

    row = pd.DataFrame([values], columns=FEATURES)
    predictions, confidences = predict_rows(row)

    prediction = int(predictions[0])
    confidence = safe_float(confidences[0]) if not np.isnan(confidences[0]) else None

    source_note = describe_field_sources(field_sources)

    if prediction == 1:
        result = "🚨 Disaster Alert!"
        status = "Danger"
        alert = f"Immediate action required. {source_note}"
    else:
        result = "✅ Safe"
        status = "Safe"
        alert = f"No immediate threat. {source_note}"

    sensor_data = {
        "filename": uploaded_file.filename,
        "values": {key: safe_float(value) for key, value in values.items()},
        "field_sources": field_sources,
    }

    save_prediction(
        user_id=session["user_id"],
        prediction_type="Image OCR Prediction",
        result=result,
        status=status,
        confidence=confidence,
        rows_processed=1,
        disaster_count=prediction,
        safe_count=1 - prediction,
        sensor_data=sensor_data,
    )

    chart_data = {
        "type": "single",
        "labels": FEATURES,
        "values": [safe_float(values[f]) for f in FEATURES],
        "predictions": [prediction],
        "confidence": confidence,
        "status": status,
    }

    user = current_user()
    conn = get_db()
    history = conn.execute(
        """
        SELECT *
        FROM predictions
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT 10
        """,
        (session["user_id"],),
    ).fetchall()
    conn.close()

    return render_template(
        "index.html",
        user=user,
        history=history,
        model_ready=True,
        model_error=None,
        prediction={
            "result": result,
            "confidence": confidence,
            "status": status,
            "alert": alert,
            "rainfall": safe_float(values["rainfall"]),
            "river_level": safe_float(values["river_level"]),
            "vibration": safe_float(values["vibration"]),
            "temperature": safe_float(values["temperature"]),
            "humidity": safe_float(values["humidity"]),
        },
        chart_data=chart_data,
    )


# ---------------------------------------------------------
# Photo upload -> OCR -> prediction
#
# CSV upload has been removed on purpose: a malformed or inconsistent CSV
# was producing incorrect batch predictions. This is now the only upload
# path, and it lives right on the dashboard next to manual entry rather
# than on a separate page.
# ---------------------------------------------------------
@app.route("/predict-image", methods=["POST"])
@login_required
def predict_image():
    try:
        uploaded_file = request.files.get("sensor_image")

        if not uploaded_file or uploaded_file.filename == "":
            raise ValueError("Please choose a photo to upload.")

        filename = uploaded_file.filename.lower()
        file_ext = "." + filename.rsplit(".", 1)[-1] if "." in filename else ""

        if file_ext not in IMAGE_EXTENSIONS:
            raise ValueError(
                "Only image files are accepted here (PNG, JPG, JPEG, WEBP, "
                "BMP)."
            )

        return handle_image_upload(uploaded_file)

    except Exception as exc:
        user = current_user()
        conn = get_db()
        history = conn.execute(
            """
            SELECT *
            FROM predictions
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT 10
            """,
            (session["user_id"],),
        ).fetchall()
        conn.close()

        return render_template(
            "index.html",
            user=user,
            history=history,
            model_ready=model_ready(),
            model_error=MODEL_LOAD_ERROR,
            prediction=None,
            error=str(exc),
        )


# ---------------------------------------------------------
# Profile / settings / history
# ---------------------------------------------------------
@app.route("/profile")
@login_required
def profile():
    user = current_user()
    return render_template("profile.html", user=user)


@app.route("/history")
@login_required
def history_page():
    user = current_user()

    conn = get_db()
    history = conn.execute(
        """
        SELECT *
        FROM predictions
        WHERE user_id = ?
        ORDER BY id DESC
        """,
        (session["user_id"],),
    ).fetchall()
    conn.close()

    return render_template(
        "history.html",
        user=user,
        history=history,
    )


@app.route("/settings")
@login_required
def settings():
    return render_template("settings.html", user=current_user())


@app.route("/about")
@login_required
def about():
    return render_template("about.html", user=current_user())


# ---------------------------------------------------------
# Run
# ---------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
