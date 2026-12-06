"""Web app for the milling tool-wear models (Flask).

    python app.py            # then open http://127.0.0.1:5000

API
    GET  /api/status           is a trained model available?
    GET  /api/report           all numbers behind the dashboard
    POST /api/predict/sample   {"index": n}                       -> predict a stored labelled run
    POST /api/predict/upload   multipart: file (CSV), DOC, feed, material -> predict a new raw run
"""
import io
import os

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

import milling_core as mc

BASE = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(BASE, "artifacts")
MIN_SAMPLES, MAX_SAMPLES = 500, 200_000
app = Flask(__name__, static_folder=os.path.join(BASE, "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024

_cache = {}


def bundle():
    path = os.path.join(ART, "milling_models.joblib")
    if not os.path.exists(path):
        return None
    mtime = os.path.getmtime(path)
    if _cache.get("mtime") != mtime:                     # reload automatically after re-training
        _cache.update(mtime=mtime, bundle=joblib.load(path), samples=None)
    return _cache["bundle"]


def samples_frame():
    if _cache.get("samples") is None:
        _cache["samples"] = pd.read_csv(os.path.join(ART, "sample_features.csv"))
    return _cache["samples"]


def predict_features(b, frame):
    """frame: one-row DataFrame with the training feature columns."""
    frame = frame[b["feature_columns"]]
    vb = float(b["regressor"].predict(frame)[0])
    labels, edges = b["wear_labels"], b["wear_bin_edges"]
    cv = b["cv_metrics"]["regression"]
    result = {"predicted_vb": round(vb, 4), "stage_from_regression": labels[int(np.digitize(vb, edges))],
              "stage_from_classifier": labels[int(b["classifier"].predict(frame)[0])],
              "typical_error_mm": round(cv["MAE"], 4), "regressor": b["regressor_name"],
              "classifier": b["classifier_name"], "wear_bin_edges": edges, "wear_labels": labels}
    if hasattr(b["classifier"], "predict_proba"):
        proba = b["classifier"].predict_proba(frame)[0]
        classes = list(b["classifier"].classes_)
        result["stage_probabilities"] = {labels[k]: round(float(proba[classes.index(k)]), 4) if k in classes else 0.0
                                         for k in range(len(labels))}
    return result


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/status")
def status():
    b = bundle()
    if b is None:
        return jsonify(trained=False, message="No trained model yet. Run: python train.py")
    return jsonify(trained=True, regressor=b["regressor_name"], classifier=b["classifier_name"],
                   created=b["created"])


@app.get("/api/report")
def report():
    path = os.path.join(ART, "report.json")
    if not os.path.exists(path):
        return jsonify(error="report.json not found. Run: python train.py"), 404
    return send_from_directory(ART, "report.json", mimetype="application/json", max_age=0)


@app.get("/api/sample_run.csv")
def sample_run_csv():
    return send_from_directory(ART, "sample_run.csv", as_attachment=True)


@app.post("/api/predict/sample")
def predict_sample():
    b = bundle()
    if b is None:
        return jsonify(error="No trained model. Run: python train.py"), 503
    try:
        idx = int((request.get_json(silent=True) or {}).get("index"))
        frame = samples_frame()
        row = frame.iloc[[idx]]
    except Exception:
        return jsonify(error="Invalid sample index."), 400
    result = predict_features(b, row)
    result.update(actual_vb=float(row["VB"].iloc[0]), case=int(row["case"].iloc[0]), run=int(row["run"].iloc[0]),
                  note="This run was part of the training data, so it shows the plumbing, not accuracy. "
                       "Honest accuracy is on the Dashboard (leave-one-case-out).")
    return jsonify(result)


def parse_signal_csv(raw_bytes):
    """CSV with the six channels as columns (header names or, without header, in the standard order)."""
    text = raw_bytes.decode("utf-8", errors="replace")
    df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
    lowered = {c.strip().lower(): c for c in df.columns}
    wanted = {c.lower(): c for c in mc.CHANNELS}
    if all(k in lowered for k in wanted):
        df = df[[lowered[k] for k in wanted]]
        df.columns = list(wanted.values())
    else:                                                  # maybe no header: re-read and take the first six columns
        df = pd.read_csv(io.StringIO(text), sep=None, engine="python", header=None)
        df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")
        if df.shape[1] < 6:
            raise ValueError("The CSV needs 6 columns: " + ", ".join(mc.CHANNELS))
        df = df.iloc[:, :6]
        df.columns = mc.CHANNELS
    df = df.apply(pd.to_numeric, errors="coerce")
    return df


@app.post("/api/predict/upload")
def predict_upload():
    b = bundle()
    if b is None:
        return jsonify(error="No trained model. Run: python train.py"), 503
    file = request.files.get("file")
    if file is None:
        return jsonify(error="Please choose a CSV file with the six sensor channels."), 400
    try:
        doc, feed, material = (float(request.form["DOC"]), float(request.form["feed"]), int(float(request.form["material"])))
    except (KeyError, ValueError):
        return jsonify(error="DOC, feed and material must be numbers."), 400
    try:
        df = parse_signal_csv(file.read())
    except Exception as error:
        return jsonify(error=f"Could not read the CSV: {error}"), 400
    if not (MIN_SAMPLES <= len(df) <= MAX_SAMPLES):
        return jsonify(error=f"The run has {len(df)} samples; expected between {MIN_SAMPLES} and {MAX_SAMPLES} "
                             f"(NASA runs have about 9000 at 250 Hz)."), 400
    run = {c: df[c].to_numpy(float) for c in mc.CHANNELS}
    run.update(DOC=doc, feed=feed, material=material)
    frame = pd.DataFrame([mc.extract_run_features(run)])
    result = predict_features(b, frame)

    step = max(1, len(df) // 300)                          # small preview of each cleaned signal for the chart
    previews, corrupt = {}, {}
    for c in mc.CHANNELS:
        cleaned, n_bad = mc.clean_signal(run[c])
        previews[c] = [round(float(v), 4) for v in cleaned[::step]]
        corrupt[c] = n_bad
    result.update(n_samples=int(len(df)), signal_preview=previews, corrupt_samples=corrupt,
                  channel_rms={c: round(float(frame[f"{c}_rms"].iloc[0]), 4) for c in mc.CHANNELS})
    return jsonify(result)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Milling tool-wear app -> http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
