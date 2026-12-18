"""
app.py
------
Minimal Flask backend serving Objectives 1-4 simulations across multiple built-in
and user-uploaded datasets, plus cross-dataset model reaction benchmarking.
"""
from __future__ import annotations

import io
import os
import re

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

from .obj2_rl import run_objective2_simulation
from .objectives_engine import (
    analyze_single_event,
    run_cross_dataset_comparison,
    run_objective1_simulation,
    run_objective3_simulation,
    run_objective4_simulation,
)
from .qcri_core import (
    FLOW_FEATURES,
    generate_hospital_telemetry_dataset,
    generate_nisq_stress_dataset,
    load_qusecdyn_dataset,
    normalize_dataframe_schema,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "QuSecDyn_QOSL_dataset1.csv")
FRONTEND_DIST = os.path.join(BASE_DIR, "frontend", "dist")

app = Flask(__name__, static_folder=FRONTEND_DIST, static_url_path="")

# In-memory registry of datasets & cached runs (keyed by (dataset_id, objective))
_DATASETS: dict[str, dict] = {}
_CACHE: dict[str, dict] = {}


def _init_datasets() -> None:
    if _DATASETS:
        return
    df_q = load_qusecdyn_dataset(DATA_PATH)
    df_h = generate_hospital_telemetry_dataset(n=2400, seed=42)
    df_n = generate_nisq_stress_dataset(df_q, seed=99)

    _DATASETS["qusecdyn"] = {
        "id": "qusecdyn",
        "name": "QuSecDyn_QOSL_dataset1.csv",
        "description": "Primary quantum & adversarial attack telemetry (Shor, Grover, Quantum Adversarial)",
        "source": "built-in",
        "df": df_q,
    }
    _DATASETS["hospital_iomt"] = {
        "id": "hospital_iomt",
        "name": "Hospital_IoMT_Telemetry (QCRISP)",
        "description": "14 clinical/IT hospital assets (RSA, ECDSA, ECDH, DH, AES, AI models)",
        "source": "built-in",
        "df": df_h,
    }
    _DATASETS["nisq_stress"] = {
        "id": "nisq_stress",
        "name": "QuSecDyn_NISQ_HighNoise_Stress",
        "description": "High-noise NISQ & depolarising perturbation stress variant of QuSecDyn",
        "source": "built-in",
        "df": df_n,
    }


def get_dataset(dataset_id: str | None = None) -> tuple[str, dict]:
    _init_datasets()
    key = dataset_id if (dataset_id and dataset_id in _DATASETS) else "qusecdyn"
    return key, _DATASETS[key]


def _dataset_summary_meta(ds_entry: dict) -> dict:
    df = ds_entry["df"]
    return {
        "id": ds_entry["id"],
        "name": ds_entry["name"],
        "description": ds_entry["description"],
        "source": ds_entry["source"],
        "total_events": int(len(df)),
        "attack_events": int(df["binary_label"].sum()),
        "benign_events": int((df["binary_label"] == 0).sum()),
        "attack_rate_pct": round(float(df["binary_label"].mean() * 100.0), 1),
        "mean_noise": round(float(df["noise_level"].mean()), 4),
        "targets_count": int(df["target"].nunique()),
        "class_counts": {str(k): int(v) for k, v in df["attack_label"].value_counts().items()},
    }


@app.after_request
def add_cors_headers(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp


@app.route("/api/health", methods=["GET"])
def api_health():
    _init_datasets()
    req_ds = request.args.get("dataset_id", "qusecdyn")
    ds_id, ds_entry = get_dataset(req_ds)
    df = ds_entry["df"]

    step = max(1, len(df) // 10)
    sample_indices = list(range(0, min(len(df), step * 10), step))[:10]
    sample_events = []
    for idx in sample_indices:
        r = df.iloc[idx]
        sample_events.append(
            {
                "index": int(idx),
                "id": str(r["id"]),
                "target": str(r["target"]),
                "attack_label": str(r["attack_label"]),
                "raw_attack_type": str(r["raw_attack_type"]),
                "binary_label": int(r["binary_label"]),
                **{c: round(float(r[c]), 4) for c in FLOW_FEATURES},
            }
        )

    return jsonify(
        {
            "status": "ready",
            "active_dataset_id": ds_id,
            "dataset_name": ds_entry["name"],
            "total_events": int(len(df)),
            "attack_events": int(df["binary_label"].sum()),
            "benign_events": int((df["binary_label"] == 0).sum()),
            "class_counts": {str(k): int(v) for k, v in df["attack_label"].value_counts().items()},
            "targets": sorted(df["target"].unique().tolist()),
            "sample_events": sample_events,
            "datasets": [_dataset_summary_meta(v) for v in _DATASETS.values()],
            "cached_objectives": sorted(list(_CACHE.keys())),
        }
    )


@app.route("/api/dataset/upload", methods=["POST", "OPTIONS"])
def api_upload_dataset():
    if request.method == "OPTIONS":
        return ("", 204)
    _init_datasets()

    raw_name = "uploaded_dataset.csv"
    df_raw: pd.DataFrame | None = None

    if "file" in request.files:
        f = request.files["file"]
        raw_name = f.filename or raw_name
        df_raw = pd.read_csv(f.stream)
    else:
        body = request.get_json(silent=True) or {}
        csv_text = body.get("csv_text")
        raw_name = str(body.get("name", raw_name))
        if csv_text:
            df_raw = pd.read_csv(io.StringIO(csv_text))

    if df_raw is None or len(df_raw) < 15:
        return jsonify({"error": "Provide a valid CSV file with at least 15 rows."}), 400

    slug_base = re.sub(r"[^a-z0-9_]+", "_", raw_name.lower().rsplit(".", 1)[0]).strip("_") or "custom_ds"
    ds_id = f"upload_{slug_base}"
    suffix = 2
    while ds_id in _DATASETS:
        ds_id = f"upload_{slug_base}_{suffix}"
        suffix += 1

    df_norm = normalize_dataframe_schema(df_raw, dataset_name=raw_name)
    _DATASETS[ds_id] = {
        "id": ds_id,
        "name": raw_name,
        "description": f"User-uploaded CSV dataset ({len(df_norm):,} rows, {df_norm['target'].nunique()} targets)",
        "source": "uploaded",
        "df": df_norm,
    }

    return jsonify(
        {
            "uploaded": _dataset_summary_meta(_DATASETS[ds_id]),
            "datasets": [_dataset_summary_meta(v) for v in _DATASETS.values()],
        }
    )


@app.route("/api/run/objective1", methods=["POST", "OPTIONS"])
def api_obj1():
    if request.method == "OPTIONS":
        return ("", 204)
    body = request.get_json(silent=True) or {}
    ds_id, ds_entry = get_dataset(body.get("dataset_id"))
    grover_qubits = int(body.get("grover_qubits", 4))
    shor_N = int(body.get("shor_N", 15))
    raw_noise = body.get("noise_p", "auto")
    noise_p = "auto" if (raw_noise is None or str(raw_noise).lower() == "auto") else float(raw_noise)
    q_budget = int(body.get("q_budget", 4096))
    res = run_objective1_simulation(
        grover_qubits=grover_qubits, shor_N=shor_N, noise_p=noise_p, q_budget=q_budget, df=ds_entry["df"]
    )
    res["dataset_id"] = ds_id
    res["dataset_name"] = ds_entry["name"]
    _CACHE[f"{ds_id}:objective1"] = res
    return jsonify(res)


@app.route("/api/run/objective2", methods=["POST", "OPTIONS"])
def api_obj2():
    if request.method == "OPTIONS":
        return ("", 204)
    body = request.get_json(silent=True) or {}
    ds_id, ds_entry = get_dataset(body.get("dataset_id"))
    episodes = int(body.get("episodes", 35))
    qml_epochs = int(body.get("qml_epochs", 20))
    res = run_objective2_simulation(ds_entry["df"], episodes=episodes, qml_epochs=qml_epochs)
    res["dataset_id"] = ds_id
    res["dataset_name"] = ds_entry["name"]
    _CACHE[f"{ds_id}:objective2"] = res
    return jsonify(res)


@app.route("/api/run/objective3", methods=["POST", "OPTIONS"])
def api_obj3():
    if request.method == "OPTIONS":
        return ("", 204)
    body = request.get_json(silent=True) or {}
    ds_id, ds_entry = get_dataset(body.get("dataset_id"))
    q_budget = int(body.get("q_budget", 4096))
    backend_fidelity = float(body.get("backend_fidelity", 0.99))
    res = run_objective3_simulation(ds_entry["df"], q_budget=q_budget, backend_fidelity=backend_fidelity)
    res["dataset_id"] = ds_id
    res["dataset_name"] = ds_entry["name"]
    _CACHE[f"{ds_id}:objective3"] = res
    return jsonify(res)


@app.route("/api/run/objective4", methods=["POST", "OPTIONS"])
def api_obj4():
    if request.method == "OPTIONS":
        return ("", 204)
    body = request.get_json(silent=True) or {}
    ds_id, ds_entry = get_dataset(body.get("dataset_id"))
    q_budget = int(body.get("q_budget", 4096))
    backend_fidelity = float(body.get("backend_fidelity", 0.99))
    res = run_objective4_simulation(ds_entry["df"], q_budget=q_budget, backend_fidelity=backend_fidelity)
    res["dataset_id"] = ds_id
    res["dataset_name"] = ds_entry["name"]
    _CACHE[f"{ds_id}:objective4"] = res
    return jsonify(res)


@app.route("/api/run/all", methods=["POST", "OPTIONS"])
def api_run_all():
    if request.method == "OPTIONS":
        return ("", 204)
    body = request.get_json(silent=True) or {}
    ds_id, ds_entry = get_dataset(body.get("dataset_id"))
    q_budget = int(body.get("q_budget", 4096))
    backend_fidelity = float(body.get("backend_fidelity", 0.99))
    episodes = int(body.get("episodes", 35))
    qml_epochs = int(body.get("qml_epochs", 20))
    df = ds_entry["df"]

    res1 = run_objective1_simulation(noise_p=body.get("noise_p", "auto"), q_budget=q_budget, df=df)
    res2 = run_objective2_simulation(df, episodes=episodes, qml_epochs=qml_epochs)
    res3 = run_objective3_simulation(df, q_budget=q_budget, backend_fidelity=backend_fidelity)
    res4 = run_objective4_simulation(df, q_budget=q_budget, backend_fidelity=backend_fidelity)
    for r in (res1, res2, res3, res4):
        r["dataset_id"] = ds_id
        r["dataset_name"] = ds_entry["name"]
    _CACHE.update(
        {
            f"{ds_id}:objective1": res1,
            f"{ds_id}:objective2": res2,
            f"{ds_id}:objective3": res3,
            f"{ds_id}:objective4": res4,
        }
    )
    return jsonify({"dataset_id": ds_id, "objective1": res1, "objective2": res2, "objective3": res3, "objective4": res4})


@app.route("/api/run/compare", methods=["POST", "OPTIONS"])
def api_run_compare():
    if request.method == "OPTIONS":
        return ("", 204)
    _init_datasets()
    body = request.get_json(silent=True) or {}
    requested_ids = body.get("dataset_ids") or list(_DATASETS.keys())
    selected = {k: (_DATASETS[k]["name"], _DATASETS[k]["df"]) for k in requested_ids if k in _DATASETS}
    if not selected:
        selected = {k: (v["name"], v["df"]) for k, v in _DATASETS.items()}

    q_budget = int(body.get("q_budget", 4096))
    backend_fidelity = float(body.get("backend_fidelity", 0.99))
    episodes = int(body.get("episodes", 25))
    qml_epochs = int(body.get("qml_epochs", 15))

    res = run_cross_dataset_comparison(
        selected,
        q_budget=q_budget,
        backend_fidelity=backend_fidelity,
        episodes=episodes,
        qml_epochs=qml_epochs,
    )
    return jsonify(res)


@app.route("/api/predict/event", methods=["POST", "OPTIONS"])
def api_predict_event():
    if request.method == "OPTIONS":
        return ("", 204)
    body = request.get_json(silent=True) or {}
    ds_id, ds_entry = get_dataset(body.get("dataset_id"))
    q_budget = int(body.get("q_budget", 4096))
    backend_fidelity = float(body.get("backend_fidelity", 0.99))
    res = analyze_single_event(ds_entry["df"], body, q_budget=q_budget, backend_fidelity=backend_fidelity)
    res["dataset_id"] = ds_id
    return jsonify(res)


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path: str):
    if os.path.isdir(FRONTEND_DIST):
        target = os.path.join(FRONTEND_DIST, path)
        if path and os.path.exists(target):
            return send_from_directory(FRONTEND_DIST, path)
        index_html = os.path.join(FRONTEND_DIST, "index.html")
        if os.path.exists(index_html):
            return send_from_directory(FRONTEND_DIST, "index.html")
    return jsonify(
        {
            "message": "QuSecDyn minimal API is running.",
            "endpoints": [
                "/api/health",
                "/api/dataset/upload",
                "/api/run/objective1",
                "/api/run/objective2",
                "/api/run/objective3",
                "/api/run/objective4",
                "/api/run/all",
                "/api/run/compare",
                "/api/predict/event",
            ],
        }
    )


if __name__ == "__main__":
    _init_datasets()
    app.run(host="127.0.0.1", port=5050, debug=False)
