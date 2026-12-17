"""
app.py
------
Minimal Flask backend serving Objectives 1-4 simulations for QuSecDyn_QOSL_dataset1.csv
and static frontend build (if present). Keeps API footprint strictly to what is necessary.
"""
from __future__ import annotations

import os
from functools import lru_cache

from flask import Flask, jsonify, request, send_from_directory

from .obj2_rl import run_objective2_simulation
from .objectives_engine import (
    analyze_single_event,
    run_objective1_simulation,
    run_objective3_simulation,
    run_objective4_simulation,
)
from .qcri_core import FLOW_FEATURES, load_qusecdyn_dataset

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "QuSecDyn_QOSL_dataset1.csv")
FRONTEND_DIST = os.path.join(BASE_DIR, "frontend", "dist")

app = Flask(__name__, static_folder=FRONTEND_DIST, static_url_path="")

# Minimal cache so re-opening tabs is instant unless parameters change
_CACHE: dict[str, dict] = {}


@lru_cache(maxsize=1)
def get_dataset():
    return load_qusecdyn_dataset(DATA_PATH)


@app.after_request
def add_cors_headers(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return resp


@app.route("/api/health", methods=["GET"])
def api_health():
    df = get_dataset()
    sample_events = []
    for idx in [0, 2, 4, 8, 12, 25, 40, 75, 110, 150]:
        if idx < len(df):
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
            "dataset_name": "QuSecDyn_QOSL_dataset1.csv",
            "total_events": int(len(df)),
            "attack_events": int(df["binary_label"].sum()),
            "benign_events": int((df["binary_label"] == 0).sum()),
            "class_counts": {str(k): int(v) for k, v in df["attack_label"].value_counts().items()},
            "targets": sorted(df["target"].unique().tolist()),
            "sample_events": sample_events,
            "cached_objectives": sorted(list(_CACHE.keys())),
        }
    )


@app.route("/api/run/objective1", methods=["POST", "OPTIONS"])
def api_obj1():
    if request.method == "OPTIONS":
        return ("", 204)
    body = request.get_json(silent=True) or {}
    grover_qubits = int(body.get("grover_qubits", 4))
    shor_N = int(body.get("shor_N", 15))
    noise_p = float(body.get("noise_p", 0.001))
    q_budget = int(body.get("q_budget", 4096))
    res = run_objective1_simulation(
        grover_qubits=grover_qubits, shor_N=shor_N, noise_p=noise_p, q_budget=q_budget
    )
    _CACHE["objective1"] = res
    return jsonify(res)


@app.route("/api/run/objective2", methods=["POST", "OPTIONS"])
def api_obj2():
    if request.method == "OPTIONS":
        return ("", 204)
    body = request.get_json(silent=True) or {}
    episodes = int(body.get("episodes", 35))
    qml_epochs = int(body.get("qml_epochs", 20))
    df = get_dataset()
    res = run_objective2_simulation(df, episodes=episodes, qml_epochs=qml_epochs)
    _CACHE["objective2"] = res
    return jsonify(res)


@app.route("/api/run/objective3", methods=["POST", "OPTIONS"])
def api_obj3():
    if request.method == "OPTIONS":
        return ("", 204)
    body = request.get_json(silent=True) or {}
    q_budget = int(body.get("q_budget", 4096))
    backend_fidelity = float(body.get("backend_fidelity", 0.99))
    df = get_dataset()
    res = run_objective3_simulation(df, q_budget=q_budget, backend_fidelity=backend_fidelity)
    _CACHE["objective3"] = res
    return jsonify(res)


@app.route("/api/run/objective4", methods=["POST", "OPTIONS"])
def api_obj4():
    if request.method == "OPTIONS":
        return ("", 204)
    body = request.get_json(silent=True) or {}
    q_budget = int(body.get("q_budget", 4096))
    backend_fidelity = float(body.get("backend_fidelity", 0.99))
    df = get_dataset()
    res = run_objective4_simulation(df, q_budget=q_budget, backend_fidelity=backend_fidelity)
    _CACHE["objective4"] = res
    return jsonify(res)


@app.route("/api/run/all", methods=["POST", "OPTIONS"])
def api_run_all():
    if request.method == "OPTIONS":
        return ("", 204)
    body = request.get_json(silent=True) or {}
    q_budget = int(body.get("q_budget", 4096))
    backend_fidelity = float(body.get("backend_fidelity", 0.99))
    episodes = int(body.get("episodes", 35))
    qml_epochs = int(body.get("qml_epochs", 20))
    df = get_dataset()
    res1 = run_objective1_simulation(q_budget=q_budget)
    res2 = run_objective2_simulation(df, episodes=episodes, qml_epochs=qml_epochs)
    res3 = run_objective3_simulation(df, q_budget=q_budget, backend_fidelity=backend_fidelity)
    res4 = run_objective4_simulation(df, q_budget=q_budget, backend_fidelity=backend_fidelity)
    _CACHE.update({"objective1": res1, "objective2": res2, "objective3": res3, "objective4": res4})
    return jsonify({"objective1": res1, "objective2": res2, "objective3": res3, "objective4": res4})


@app.route("/api/predict/event", methods=["POST", "OPTIONS"])
def api_predict_event():
    if request.method == "OPTIONS":
        return ("", 204)
    body = request.get_json(silent=True) or {}
    q_budget = int(body.get("q_budget", 4096))
    backend_fidelity = float(body.get("backend_fidelity", 0.99))
    df = get_dataset()
    res = analyze_single_event(df, body, q_budget=q_budget, backend_fidelity=backend_fidelity)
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
            "message": "QuSecDyn minimal API is running. Start frontend dev server or build frontend/dist.",
            "endpoints": [
                "/api/health",
                "/api/run/objective1",
                "/api/run/objective2",
                "/api/run/objective3",
                "/api/run/objective4",
                "/api/run/all",
                "/api/predict/event",
            ],
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
