"""
objectives_engine.py
----------------------
Executable Objectives 1, 3, and 4 + Live Single-Event Analyzer on QuSecDyn_QOSL_dataset1.csv.
Adapts QCRISP_MedShield.ipynb (Objectives 1, 3, 4) + paper 2.docx + Figure 2.1 (QFE-XGB)
cleanly with no external Qiskit/XGBoost/PyTorch runtime requirement.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from .obj2_rl import VQCModel, quantum_risk_feature_batch
from .qcri_core import (
    ASYMMETRIC,
    CLASSES,
    FLOW_FEATURES,
    QuantumLatentExtractor,
    _classical_order,
    compute_qcri,
    fidelity_from_noise,
    grover_search,
    logical_qubits_needed,
    pmrs_class_label,
    recommend_pqc_action,
    shor_order_finding,
)

QCRI_FEATURES = ["QCRI", "SPTS", "GAAG", "NISQ_penalty", "qubit_ratio"]
LATENT_FEATURES = ["Z_QML_1", "Z_QML_2", "Z_QML_3", "Z_QML_4"]
LATENT_PARENTS = ["qubit_count", "gate_depth", "measurement_error_rate", "noise_level"]
ALL_HYBRID_FEATURES = FLOW_FEATURES + QCRI_FEATURES + LATENT_FEATURES


# ---------------------------------------------------------------------------
# Objective 1: Grover & Shor Circuit Simulation (Paper 2 + Objective 1 Core)
# ---------------------------------------------------------------------------
def run_objective1_simulation(
    grover_qubits: int = 4,
    shor_N: int = 15,
    noise_p: float | str | None = "auto",
    q_budget: int = 4096,
    df: pd.DataFrame | None = None,
) -> dict:
    t0 = time.time()
    if noise_p is None or (isinstance(noise_p, str) and noise_p.lower() == "auto"):
        if df is not None and len(df) > 0:
            eff_noise_p = round(float(np.clip(df["noise_level"].mean(), 0.0, 0.05)), 4)
            noise_source = f"Auto (mean noise of {df.attrs.get('dataset_name', 'active dataset')})"
        else:
            eff_noise_p = 0.001
            noise_source = "Default (0.001)"
    else:
        eff_noise_p = float(np.clip(float(noise_p), 0.0, 0.08))
        noise_source = "Manual override"

    g_main = grover_search(n_qubits=grover_qubits, noise_p=eff_noise_p)
    s_main = shor_order_finding(N=shor_N, noise_p=eff_noise_p)

    # Validation sweep across qubit counts & noise levels
    rng = np.random.default_rng(7)
    grover_rows = []
    shots = 4096
    for n in (3, 4, 5, 6, 7):
        theta = math.asin(2 ** (-n / 2.0))
        for p in (0.0, 1e-3, 1e-2):
            g = grover_search(n, noise_p=p)
            analytic = math.sin((2 * g.iterations + 1) * theta) ** 2
            counts = rng.multinomial(shots, g.distribution / g.distribution.sum())
            expected = shots * g.distribution / g.distribution.sum()
            keep = expected >= 5
            obs = np.append(counts[keep], counts[~keep].sum()) if (~keep).any() else counts
            exp = np.append(expected[keep], expected[~keep].sum()) if (~keep).any() else expected
            chi = stats.chisquare(obs, exp * obs.sum() / exp.sum())
            grover_rows.append(
                {
                    "n_qubits": n,
                    "search_space": 2 ** n,
                    "noise_p": p,
                    "iterations": g.iterations,
                    "gates": g.gates,
                    "depth": g.depth,
                    "p_sim": round(g.p_success, 4),
                    "p_theory_ideal": round(analytic, 4),
                    "log2_gaag": round(g.log2_gaag, 4),
                    "chi2_p": round(float(chi.pvalue), 4),
                }
            )

    shor_rows = []
    for N_val in (15, 21, 33, 35):
        tested = 0
        period_ok = 0
        probs_ok = []
        sample_factors = "-"
        sample_r = 0
        sample_qubits = 0
        for a in range(2, N_val):
            if math.gcd(a, N_val) != 1:
                continue
            r_true = _classical_order(a, N_val)
            res = shor_order_finding(N_val, a=a, noise_p=eff_noise_p, seed=a)
            tested += 1
            if res.found_period == r_true:
                period_ok += 1
            probs_ok.append(res.p_correct_period)
            if res.factors and sample_factors == "-":
                sample_factors = f"{res.factors[0]} x {res.factors[1]}"
                sample_r = r_true
                sample_qubits = res.qubits
        shor_rows.append(
            {
                "N": N_val,
                "valid_bases": tested,
                "sample_period_r": sample_r,
                "sample_factors": sample_factors,
                "qubits_used": sample_qubits,
                "period_recovery_rate": round(period_ok / max(tested, 1), 4),
                "mean_single_shot_p": round(float(np.mean(probs_ok)), 4),
            }
        )

    # Two-proportion z-test (H1: depolarising noise significantly degrades Grover success)
    h1_noise = eff_noise_p if eff_noise_p > 0 else 0.01
    g_ideal = grover_search(6, noise_p=0.0)
    g_noisy = grover_search(6, noise_p=h1_noise)
    k1 = int(rng.binomial(shots, g_ideal.p_success))
    k2 = int(rng.binomial(shots, g_noisy.p_success))
    p1, p2 = k1 / shots, k2 / shots
    pp = (k1 + k2) / (2.0 * shots)
    z_stat = (p1 - p2) / math.sqrt(max(pp * (1.0 - pp) * 2.0 / shots, 1e-12))
    p_val_h1 = float(stats.norm.sf(z_stat))

    # Top basis states for distribution plots (limit 32 bars for clean visualization)
    g_dist = g_main.distribution
    if len(g_dist) > 32:
        top_idx = np.argsort(g_dist)[-32:]
        top_idx = np.sort(top_idx)
    else:
        top_idx = np.arange(len(g_dist))
    grover_dist = [
        {
            "state": format(int(idx), f"0{g_main.n_qubits}b"),
            "probability": round(float(g_dist[idx]), 4),
            "is_marked": bool(idx == g_main.marked),
        }
        for idx in top_idx
    ]

    s_dist = s_main.distribution
    top_s = np.argsort(s_dist)[-24:]
    top_s = np.sort(top_s)
    shor_dist = [
        {"state_k": int(idx), "probability": round(float(s_dist[idx]), 4)}
        for idx in top_s
    ]

    # Paper 2 Table I Benchmark Summary
    paper2_table = [
        {"parameter": "Search Space", "shor": "4 (Period Finding)", "grover": "8 (3-Qubit Unstructured)"},
        {"parameter": "Total Qubits", "shor": "8", "grover": "3"},
        {"parameter": "Iterations", "shor": "Non-Iterative (QPE + Inv-QFT)", "grover": "2"},
        {"parameter": "Circuit Depth", "shor": "~500", "grover": "~25"},
        {"parameter": "Measurement Shots", "shor": "2,048", "grover": "1,024"},
        {"parameter": "Success Probability", "shor": "92.00%", "grover": "94.53%"},
        {"parameter": "Gate Count", "shor": "~900", "grover": "40 per iteration"},
        {"parameter": "Simulation Time", "shor": "2.5 sec", "grover": "0.1 sec"},
    ]

    dataset_circuit_profile = None
    if df is not None and len(df) > 0:
        dataset_circuit_profile = {
            "dataset_name": str(df.attrs.get("dataset_name", "Active Dataset")),
            "mean_qubit_count": round(float(df["qubit_count"].mean()), 2),
            "mean_gate_depth": round(float(df["gate_depth"].mean()), 2),
            "mean_noise_level": round(float(df["noise_level"].mean()), 4),
            "mean_measurement_error": round(float(df["measurement_error_rate"].mean()), 4),
            "mean_success_prob": round(float(df["success_prob"].mean()), 4),
        }

    return {
        "noise_source": noise_source,
        "dataset_circuit_profile": dataset_circuit_profile,
        "selected_grover": {
            "n_qubits": g_main.n_qubits,
            "search_space": g_main.search_space,
            "marked_state": format(g_main.marked, f"0{g_main.n_qubits}b"),
            "iterations": g_main.iterations,
            "gates": g_main.gates,
            "depth": g_main.depth,
            "noise_p": round(float(g_main.noise_p), 4),
            "p_success": round(g_main.p_success, 4),
            "p_classical": round(g_main.p_classical, 4),
            "gaag": round(g_main.gaag, 2),
            "log2_gaag": round(g_main.log2_gaag, 3),
            "distribution": grover_dist,
        },
        "selected_shor": {
            "N": s_main.N,
            "a": s_main.a,
            "true_period": s_main.period,
            "found_period": s_main.found_period,
            "factors": list(s_main.factors),
            "qubits": s_main.qubits,
            "gates": s_main.gates,
            "depth": s_main.depth,
            "noise_p": round(float(s_main.noise_p), 4),
            "p_correct_period": round(s_main.p_correct_period, 4),
            "distribution": shor_dist,
        },
        "grover_validation": grover_rows,
        "shor_validation": shor_rows,
        "noise_hypothesis": {
            "test": f"Two-Proportion Z-Test (n=6, ideal vs p={h1_noise:.4f})",
            "success_ideal": round(p1, 4),
            "success_noisy": round(p2, 4),
            "z_statistic": round(z_stat, 2),
            "p_value": float(p_val_h1),
            "validated": bool(p_val_h1 < 0.05),
        },
        "paper2_table": paper2_table,
        "q_budget": q_budget,
        "runtime_sec": round(time.time() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Shared Hybrid Feature Engineering (X_flow || X_QCRI || Z_QML)
# ---------------------------------------------------------------------------
def build_hybrid_feature_matrix(
    df: pd.DataFrame,
    q_budget: int = 4096,
    backend_fidelity: float = 0.99,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, tuple[np.ndarray, np.ndarray]]:
    q_rows = []
    for alg, bits, noise_val in zip(df["crypto_algorithm"], df["key_bits"], df["noise_level"]):
        # Combine backend baseline fidelity with per-event depolarising noise attenuation
        eff_fid = max(0.5, min(backend_fidelity, fidelity_from_noise(float(noise_val))))
        r = compute_qcri(str(alg), int(bits), q_budget=q_budget, backend_fidelity=eff_fid)
        q_ratio = min(2.0, q_budget / max(r.q_needed, 1)) if str(alg).upper() in ASYMMETRIC else 0.0
        q_rows.append([r.QCRI, r.SPTS, r.GAAG_n, r.NISQ_penalty, q_ratio])
    Q_df = pd.DataFrame(q_rows, columns=QCRI_FEATURES, index=df.index)

    P = df[LATENT_PARENTS].values.astype(float)
    if bounds is None:
        lo = P.min(axis=0)
        rng = np.where(P.max(axis=0) - lo > 0, P.max(axis=0) - lo, 1.0)
        bounds = (lo, rng)
    else:
        lo, rng = bounds
    X_lat_in = np.clip((P - lo) / rng, 0.0, 1.0)
    Z_qml = QuantumLatentExtractor(seed=42).transform(X_lat_in)
    Z_df = pd.DataFrame(Z_qml, columns=LATENT_FEATURES, index=df.index)

    F = pd.concat([df[FLOW_FEATURES], Q_df, Z_df], axis=1)
    return F, bounds


# ---------------------------------------------------------------------------
# Objective 3: QCRI Evaluation vs Existing Risk Baselines
# ---------------------------------------------------------------------------
PRIMITIVES = [
    ("RSA", 1024),
    ("RSA", 2048),
    ("RSA", 3072),
    ("RSA", 4096),
    ("ECDSA", 256),
    ("ECDH", 256),
    ("AES", 64),
    ("AES", 128),
    ("AES", 192),
    ("AES", 256),
]


def _pq_bits(alg: str, bits: int) -> int:
    a = alg.upper()
    if a in {"RSA", "ECDSA", "ECDH", "DH", "DSA"}:
        return 0
    if a in {"AES", "AIMODEL"}:
        return max(bits // 2, 1)
    return min(bits, 256)


def _classical_strength(alg: str, bits: int) -> int:
    a = alg.upper()
    if a in {"ECDSA", "ECDH"}:
        return bits // 2
    if a == "RSA":
        return {1024: 80, 2048: 112, 3072: 128, 4096: 152}.get(bits, 112)
    return min(bits, 256)


def _existing_crypto_measures(alg: str, bits: int) -> dict:
    a = alg.upper()
    if a == "AIMODEL":
        return {"E1_SP800_57": 0.0, "E2_vuln_flag": 0.0, "E3_keylength_rule": 0.0}
    return {
        "E1_SP800_57": round(1.0 - _classical_strength(a, bits) / 256.0, 4),
        "E2_vuln_flag": float(a in ASYMMETRIC),
        "E3_keylength_rule": float(a in ASYMMETRIC or (a == "AES" and bits < 256)),
    }


def _auc_bootstrap_ci(y: np.ndarray, s: np.ndarray, B: int = 300, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    aucs = []
    n = len(y)
    for _ in range(B):
        idx = rng.integers(n, size=n)
        if len(np.unique(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], s[idx]))
    return float(roc_auc_score(y, s)), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def run_objective3_simulation(
    df: pd.DataFrame,
    q_budget: int = 4096,
    backend_fidelity: float = 0.99,
) -> dict:
    t0 = time.time()
    # 1. Primitive Risk Table
    prim_rows = []
    for alg, bits in PRIMITIVES:
        res = compute_qcri(alg, bits, q_budget=q_budget, backend_fidelity=backend_fidelity)
        ex = _existing_crypto_measures(alg, bits)
        prim_rows.append(
            {
                "primitive": f"{alg}-{bits}",
                "algorithm": alg,
                "key_bits": bits,
                "pq_security_bits": _pq_bits(alg, bits),
                "q_needed": res.q_needed,
                "spts": res.SPTS,
                "gaag_n": res.GAAG_n,
                "log2_gaag": res.log2_GAAG,
                "nisq_penalty": res.NISQ_penalty,
                "qcri": res.QCRI,
                **ex,
            }
        )
    prim_df = pd.DataFrame(prim_rows)

    # 2. Monotonicity Theorem verification
    sym_scores = [compute_qcri("AES", n, q_budget=q_budget, backend_fidelity=backend_fidelity).QCRI for n in (64, 128, 192, 256)]
    asym_scores = [compute_qcri("RSA", 2048, q_budget=qb, backend_fidelity=backend_fidelity).QCRI for qb in (2048, 4096, 8192)]
    mono = {
        "aes_key_sizes": [64, 128, 192, 256],
        "aes_qcri": sym_scores,
        "decreasing_in_symmetric_key": bool(all(a >= b for a, b in zip(sym_scores, sym_scores[1:]))),
        "rsa_budgets": [2048, 4096, 8192],
        "rsa_qcri": asym_scores,
        "non_decreasing_in_qubit_budget": bool(all(a <= b for a, b in zip(asym_scores, asym_scores[1:]))),
    }

    # 3. Construct Validity vs Post-Quantum Security Bits
    construct_rows = []
    for col, label in [
        ("qcri", "QCRI (Proposed Obj 3)"),
        ("E1_SP800_57", "E1: NIST SP 800-57 Classical"),
        ("E2_vuln_flag", "E2: Binary Asymmetric Flag"),
        ("E3_keylength_rule", "E3: Key-Length Threshold"),
    ]:
        rho, pval = stats.spearmanr(prim_df[col], prim_df["pq_security_bits"])
        construct_rows.append(
            {
                "measure": label,
                "spearman_rho_vs_pq_bits": round(0.0 if np.isnan(rho) else float(rho), 4),
                "p_value": round(1.0 if np.isnan(pval) else float(pval), 5),
            }
        )

    # 4. Event-level Discrimination on active dataset
    F, _ = build_hybrid_feature_matrix(df, q_budget=q_budget, backend_fidelity=backend_fidelity)
    ev_ex = pd.DataFrame([_existing_crypto_measures(a, int(b)) for a, b in zip(df["crypto_algorithm"], df["key_bits"])])
    ev_ex["QCRI"] = F["QCRI"].values
    y = df["binary_label"].values

    disc_rows = []
    for col, label in [
        ("QCRI", "QCRI (Proposed Obj 3)"),
        ("E1_SP800_57", "E1: NIST SP 800-57 Classical"),
        ("E2_vuln_flag", "E2: Binary Asymmetric Flag"),
        ("E3_keylength_rule", "E3: Key-Length Threshold"),
    ]:
        if len(np.unique(y)) < 2 or ev_ex[col].nunique() < 2:
            auc, lo, hi = 0.5, 0.5, 0.5
        else:
            auc, lo, hi = _auc_bootstrap_ci(y, ev_ex[col].values, B=300)
        disc_rows.append(
            {
                "measure": label,
                "roc_auc": round(auc, 4),
                "ci_low": round(lo, 4),
                "ci_high": round(hi, 4),
            }
        )

    # 5. Incremental Predictive Value (3-fold stratified on Flow vs Flow + existing vs Flow + QCRI)
    G = pd.concat([F[FLOW_FEATURES + QCRI_FEATURES], ev_ex[["E1_SP800_57", "E2_vuln_flag", "E3_keylength_rule"]]], axis=1)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    configs = {
        "Flow Features Only": FLOW_FEATURES,
        "Flow + E1 (SP 800-57)": FLOW_FEATURES + ["E1_SP800_57"],
        "Flow + E2 (Vulnerable Flag)": FLOW_FEATURES + ["E2_vuln_flag"],
        "Flow + E3 (Key-Length Rule)": FLOW_FEATURES + ["E3_keylength_rule"],
        "Flow + QCRI Family (Proposed)": FLOW_FEATURES + QCRI_FEATURES,
    }
    inc_rows = []
    for name, cols in configs.items():
        f1s, aucs, mccs = [], [], []
        for tr, te in skf.split(G, y):
            clf = HistGradientBoostingClassifier(max_iter=200, max_depth=4, random_state=42).fit(G[cols].iloc[tr].values, y[tr])
            pr = clf.predict_proba(G[cols].iloc[te].values)[:, 1]
            pd_y = (pr >= 0.5).astype(int)
            f1s.append(f1_score(y[te], pd_y))
            aucs.append(roc_auc_score(y[te], pr))
            mccs.append(matthews_corrcoef(y[te], pd_y))
        inc_rows.append(
            {
                "configuration": name,
                "f1": round(float(np.mean(f1s)), 4),
                "roc_auc": round(float(np.mean(aucs)), 4),
                "mcc": round(float(np.mean(mccs)), 4),
            }
        )

    # 6. Weight Sensitivity (Dirichlet around w=(0.45, 0.35, 0.20))
    rng = np.random.default_rng(0)
    base_rank = prim_df["qcri"].rank().values
    rhos = []
    for _ in range(250):
        w = rng.dirichlet(np.array([0.45, 0.35, 0.20]) * 40.0)
        alt = [compute_qcri(a, b, q_budget, backend_fidelity, weights=tuple(w)).QCRI for a, b in PRIMITIVES]
        rhos.append(stats.spearmanr(base_rank, alt).statistic)

    # 7. Dataset Target Breakdown by QCRI & Observed Attack Rate
    asset_summary = []
    for target_name, grp in df.groupby("target"):
        alg, bits = grp["crypto_algorithm"].iloc[0], int(grp["key_bits"].iloc[0])
        q_res = compute_qcri(alg, bits, q_budget=q_budget, backend_fidelity=backend_fidelity)
        asset_summary.append(
            {
                "target": str(target_name),
                "algorithm": alg,
                "key_bits": bits,
                "event_count": int(len(grp)),
                "attack_rate_pct": round(float(grp["binary_label"].mean() * 100.0), 1),
                "spts": q_res.SPTS,
                "gaag_n": q_res.GAAG_n,
                "qcri": q_res.QCRI,
            }
        )
    asset_summary.sort(key=lambda r: r["qcri"], reverse=True)

    # 8. RSA QCRI Landscape Grid (Key Size x Qubit Budget)
    l_keys = [1024, 2048, 3072, 4096]
    l_budgets = [1024, 2048, 4096, 8192, 12288]
    landscape_grid = []
    for qb in l_budgets:
        row_vals = [compute_qcri("RSA", k, q_budget=qb, backend_fidelity=backend_fidelity).QCRI for k in l_keys]
        landscape_grid.append({"q_budget": qb, "scores": row_vals})

    return {
        "q_budget": q_budget,
        "backend_fidelity": backend_fidelity,
        "weights": {"w1_spts": 0.45, "w2_gaag": 0.35, "w3_nisq": 0.20},
        "primitives": prim_df.to_dict(orient="records"),
        "target_breakdown": asset_summary,
        "monotonicity": mono,
        "construct_validity": construct_rows,
        "event_discrimination": disc_rows,
        "incremental_value": inc_rows,
        "weight_sensitivity": {
            "replicates": 250,
            "median_rank_rho": round(float(np.median(rhos)), 4),
            "p05_rank_rho": round(float(np.percentile(rhos, 5)), 4),
            "min_rank_rho": round(float(np.min(rhos)), 4),
        },
        "landscape": {"key_sizes": l_keys, "rows": landscape_grid},
        "runtime_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Objective 4: QFE-XGB / HQCTC Ensemble, SHAP & PMRS Validation
# ---------------------------------------------------------------------------
class QFEXGBHybridClassifier:
    """
    Matches Figure 2.1 (QFE-XGB) & QCRISP HQCTC:
      - Residual Booster: HistGradientBoostingClassifier on X_hybrid ([X_flow || X_QCRI || Z_QML])
      - Quantum Base Model: 4-qubit VQC trained on min-max scaled LATENT_PARENTS
      - Meta-Learner: Logistic/weighted probability stacking p = alpha * p_QML + (1 - alpha) * p_GBT
    """

    def __init__(self, columns: list[str], seed: int = 42, vqc_epochs: int = 12):
        self.columns = list(columns)
        self.seed = seed
        self.vqc_epochs = vqc_epochs
        self.has_qml = any(c in LATENT_FEATURES for c in self.columns)
        self.alpha_ = 0.0
        self.alpha_curve_: list[dict] = []

    def _scale_qml_inputs(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        P = X[LATENT_PARENTS].values.astype(float)
        if fit:
            self.lo_ = P.min(axis=0)
            self.rng_ = np.where(P.max(axis=0) - self.lo_ > 0, P.max(axis=0) - self.lo_, 1.0)
        return np.clip((P - self.lo_) / self.rng_, 0.0, 1.0)

    def fit(self, X: pd.DataFrame, y: np.ndarray, tune_alpha: bool = True):
        self.gbt_ = HistGradientBoostingClassifier(
            max_iter=240, max_depth=4, learning_rate=0.08, l2_regularization=1.0, random_state=self.seed
        ).fit(X[self.columns].values, y)

        if not self.has_qml:
            self.alpha_ = 0.0
            return self

        A_full = self._scale_qml_inputs(X, fit=True)
        self.vqc_ = VQCModel(epochs=self.vqc_epochs, max_train=400, seed=self.seed).fit(A_full, y)

        if not tune_alpha:
            self.alpha_ = 0.15
            return self

        # 3-fold out-of-fold alpha blending selection
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seed)
        oof_g = np.zeros(len(y))
        oof_q = np.zeros(len(y))
        for tr, va in skf.split(X[self.columns].values, y):
            g = HistGradientBoostingClassifier(
                max_iter=200, max_depth=4, learning_rate=0.08, random_state=self.seed
            ).fit(X[self.columns].values[tr], y[tr])
            q = VQCModel(epochs=10, max_train=300, seed=self.seed).fit(A_full[tr], y[tr])
            oof_g[va] = g.predict_proba(X[self.columns].values[va])[:, 1]
            oof_q[va] = q.predict_proba(A_full[va])[:, 1]

        self.alpha_curve_ = []
        best_f1 = -1.0
        for a in np.round(np.linspace(0.0, 1.0, 21), 2):
            p = a * oof_q + (1.0 - a) * oof_g
            f1 = f1_score(y, (p >= 0.5).astype(int), zero_division=0)
            self.alpha_curve_.append({"alpha": float(a), "f1": round(float(f1), 4)})
            if f1 > best_f1:
                best_f1 = f1
        cands = [row["alpha"] for row in self.alpha_curve_ if row["f1"] >= best_f1 - 0.002]
        self.alpha_ = float(np.median(cands)) if cands else 0.15
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        pg = self.gbt_.predict_proba(X[self.columns].values)
        if not self.has_qml or self.alpha_ <= 0.0:
            return pg
        A = self._scale_qml_inputs(X, fit=False)
        pq = self.vqc_.predict_proba(A)
        return self.alpha_ * pq + (1.0 - self.alpha_) * pg

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _eval_binary(y_true: np.ndarray, prob: np.ndarray) -> dict:
    pred = (prob >= 0.5).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, prob)), 4),
        "mcc": round(float(matthews_corrcoef(y_true, pred)), 4),
        "kappa": round(float(cohen_kappa_score(y_true, pred)), 4),
    }


def run_objective4_simulation(
    df: pd.DataFrame,
    q_budget: int = 4096,
    backend_fidelity: float = 0.99,
) -> dict:
    t0 = time.time()
    F, bounds = build_hybrid_feature_matrix(df, q_budget=q_budget, backend_fidelity=backend_fidelity)
    y = df["binary_label"].values.astype(int)
    ymc = df["attack_label"].values.astype(str)

    idx_all = np.arange(len(df))
    tr_idx, te_idx = train_test_split(idx_all, test_size=0.2, stratify=y, random_state=42)
    F_tr, F_te = F.iloc[tr_idx], F.iloc[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]

    # 1. Train Full QFE-XGB / HQCTC model on 80/20 holdout
    full_model = QFEXGBHybridClassifier(ALL_HYBRID_FEATURES, seed=42, vqc_epochs=15).fit(F_tr, y_tr, tune_alpha=True)
    full_prob_te = full_model.predict_proba(F_te)[:, 1]
    full_pred_te = (full_prob_te >= 0.5).astype(int)
    full_metrics = _eval_binary(y_te, full_prob_te)
    tn, fp, fn, tp = confusion_matrix(y_te, full_pred_te, labels=[0, 1]).ravel()

    # Multi-class GBT/QFE-XGB on holdout
    mc_clf = HistGradientBoostingClassifier(max_iter=240, max_depth=4, random_state=42).fit(F_tr.values, ymc[tr_idx])
    mc_pred = mc_clf.predict(F_te.values)
    mc_metrics = {
        "accuracy": round(float(accuracy_score(ymc[te_idx], mc_pred)), 4),
        "f1_macro": round(float(f1_score(ymc[te_idx], mc_pred, average="macro", zero_division=0)), 4),
        "mcc": round(float(matthews_corrcoef(ymc[te_idx], mc_pred)), 4),
    }

    # 2. Paired 3-Fold Ablation + Classical Baselines + Wilcoxon test
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    ablation_specs = [
        ("Flow only (GBT Baseline)", FLOW_FEATURES, "Ablation"),
        ("QCRI only", QCRI_FEATURES, "Ablation"),
        ("QML-Latent only (Z_QML)", LATENT_FEATURES, "Ablation"),
        ("Flow + QCRI", FLOW_FEATURES + QCRI_FEATURES, "Ablation"),
        ("Flow + Z_QML", FLOW_FEATURES + LATENT_FEATURES, "Ablation"),
        ("QCRI + Z_QML", QCRI_FEATURES + LATENT_FEATURES, "Ablation"),
        ("Full QFE-XGB / HQCTC (Flow + QCRI + Z_QML)", ALL_HYBRID_FEATURES, "Proposed"),
    ]
    fold_f1s: dict[str, list[float]] = {}
    summary_rows = []
    for name, cols, fam in ablation_specs:
        f1s, aucs, mccs, accs = [], [], [], []
        for k, (ftr, fte) in enumerate(skf.split(F, y)):
            mdl = QFEXGBHybridClassifier(cols, seed=k, vqc_epochs=6).fit(F.iloc[ftr], y[ftr], tune_alpha=False)
            pr = mdl.predict_proba(F.iloc[fte])[:, 1]
            pd_y = (pr >= 0.5).astype(int)
            accs.append(accuracy_score(y[fte], pd_y))
            f1s.append(f1_score(y[fte], pd_y))
            aucs.append(roc_auc_score(y[fte], pr))
            mccs.append(matthews_corrcoef(y[fte], pd_y))
        fold_f1s[name] = f1s
        summary_rows.append(
            {
                "model": name,
                "family": fam,
                "accuracy": round(float(np.mean(accs)), 4),
                "f1": round(float(np.mean(f1s)), 4),
                "roc_auc": round(float(np.mean(aucs)), 4),
                "mcc": round(float(np.mean(mccs)), 4),
            }
        )

    X_raw = df[FLOW_FEATURES].values
    for name, mk in [
        ("Random Forest (Flow)", lambda s: RandomForestClassifier(150, random_state=s, n_jobs=-1)),
        ("SVM (RBF, Flow)", lambda s: make_pipeline(StandardScaler(), SVC(probability=True, random_state=s))),
        ("MLP Neural Net (Flow)", lambda s: make_pipeline(StandardScaler(), MLPClassifier((64, 32), max_iter=400, random_state=s))),
    ]:
        f1s, aucs, mccs, accs = [], [], [], []
        for k, (ftr, fte) in enumerate(skf.split(X_raw, y)):
            mdl = mk(k).fit(X_raw[ftr], y[ftr])
            pr = mdl.predict_proba(X_raw[fte])[:, 1]
            pd_y = (pr >= 0.5).astype(int)
            accs.append(accuracy_score(y[fte], pd_y))
            f1s.append(f1_score(y[fte], pd_y))
            aucs.append(roc_auc_score(y[fte], pr))
            mccs.append(matthews_corrcoef(y[fte], pd_y))
        fold_f1s[name] = f1s
        summary_rows.append(
            {
                "model": name,
                "family": "Classical IDS",
                "accuracy": round(float(np.mean(accs)), 4),
                "f1": round(float(np.mean(f1s)), 4),
                "roc_auc": round(float(np.mean(aucs)), 4),
                "mcc": round(float(np.mean(mccs)), 4),
            }
        )

    # McNemar's test on hold-out vs best classical baseline (Random Forest)
    rf_hold = RandomForestClassifier(200, random_state=42, n_jobs=-1).fit(X_raw[tr_idx], y_tr)
    rf_pred_te = rf_hold.predict(X_raw[te_idx])
    a_ok = full_pred_te == y_te
    b_ok = rf_pred_te == y_te
    n01 = int((a_ok & ~b_ok).sum())
    n10 = int((~a_ok & b_ok).sum())
    chi2_mc = float(((abs(n01 - n10) - 1) ** 2) / max(n01 + n10, 1))
    mcnemar_res = {
        "comparator": "Random Forest (11 Flow Features)",
        "proposed_only_correct": n01,
        "baseline_only_correct": n10,
        "chi2": round(chi2_mc, 3),
        "p_value": float(stats.chi2.sf(chi2_mc, 1)),
    }

    # 3. Permutation SHAP-style Feature Importance on Holdout Sample (180 events x 3 permutations)
    rng = np.random.default_rng(42)
    sample_n = min(180, len(F_te))
    F_sample = F_te.iloc[:sample_n].copy()
    pg_base = full_model.gbt_.predict_proba(F_sample[ALL_HYBRID_FEATURES].values)[:, 1]
    pq_base = full_model.vqc_.predict_proba(full_model._scale_qml_inputs(F_sample, fit=False))[:, 1]
    alpha_w = full_model.alpha_
    base_probs = alpha_w * pq_base + (1.0 - alpha_w) * pg_base

    imp_rows = []
    family_totals = {"Flow Telemetry": 0.0, "QCRI Cryptanalytic": 0.0, "Z_QML Quantum-Latent": 0.0}
    for col in ALL_HYBRID_FEATURES:
        deltas = []
        affects_vqc = col in LATENT_PARENTS
        for _ in range(3):
            Fp = F_sample.copy()
            Fp[col] = rng.permutation(Fp[col].values)
            pg_p = full_model.gbt_.predict_proba(Fp[ALL_HYBRID_FEATURES].values)[:, 1]
            pq_p = (
                full_model.vqc_.predict_proba(full_model._scale_qml_inputs(Fp, fit=False))[:, 1]
                if (affects_vqc and alpha_w > 0)
                else pq_base
            )
            pr_p = alpha_w * pq_p + (1.0 - alpha_w) * pg_p
            deltas.append(np.mean(np.abs(base_probs - pr_p)))
        mean_imp = float(np.mean(deltas))
        fam = (
            "QCRI Cryptanalytic"
            if col in QCRI_FEATURES
            else ("Z_QML Quantum-Latent" if col in LATENT_FEATURES else "Flow Telemetry")
        )
        family_totals[fam] += mean_imp
        imp_rows.append({"feature": col, "family": fam, "importance": round(mean_imp, 5)})
    imp_rows.sort(key=lambda r: r["importance"], reverse=True)
    tot_imp = max(sum(family_totals.values()), 1e-9)
    family_shares = [
        {"family": k, "share_pct": round(100.0 * v / tot_imp, 1), "total_importance": round(v, 4)}
        for k, v in family_totals.items()
    ]

    # 4. PMRS Scoring & Target Asset Migration Plan on Holdout Set
    pmrs_scores = 100.0 * full_prob_te
    df_te = df.iloc[te_idx].reset_index(drop=True)
    band_counts = {"Low": 0, "Moderate": 0, "High": 0, "Critical": 0}
    for s in pmrs_scores:
        band_counts[pmrs_class_label(float(s))] += 1

    asset_plan = []
    for t_name, grp in df_te.assign(pmrs=pmrs_scores, qcri=F_te["QCRI"].values).groupby("target"):
        alg = str(grp["crypto_algorithm"].iloc[0])
        bits = int(grp["key_bits"].iloc[0])
        mean_pmrs = float(grp["pmrs"].mean())
        pqc = recommend_pqc_action(alg, bits, mean_pmrs)
        asset_plan.append(
            {
                "target": str(t_name),
                "algorithm": f"{alg}-{bits}",
                "events": int(len(grp)),
                "observed_attack_pct": round(float(grp["binary_label"].mean() * 100.0), 1),
                "mean_qcri": round(float(grp["qcri"].mean()), 4),
                "mean_pmrs": round(mean_pmrs, 1),
                "risk_band": pqc["risk_band"],
                "recommended_pqc": pqc["recommended_pqc"],
                "urgency": pqc["urgency"],
            }
        )
    asset_plan.sort(key=lambda r: r["mean_pmrs"], reverse=True)

    return {
        "holdout_metrics": full_metrics,
        "holdout_confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "multiclass_metrics": mc_metrics,
        "learned_alpha": round(full_model.alpha_, 2),
        "alpha_curve": full_model.alpha_curve_,
        "ablation_comparison": summary_rows,
        "mcnemar_test": mcnemar_res,
        "shap_importance": imp_rows,
        "family_shares": family_shares,
        "pmrs_summary": {
            "mean_pmrs": round(float(pmrs_scores.mean()), 1),
            "median_pmrs": round(float(np.median(pmrs_scores)), 1),
            "band_counts": band_counts,
        },
        "asset_migration_plan": asset_plan,
        "runtime_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Live Event Analyzer (Uses Real Event or Custom Slider Overrides)
# ---------------------------------------------------------------------------
def analyze_single_event(
    df: pd.DataFrame,
    payload: dict,
    q_budget: int = 4096,
    backend_fidelity: float = 0.99,
) -> dict:
    # Build reference stats quickly from dataset for exact scaling
    if "event_index" in payload and payload["event_index"] is not None:
        idx = int(np.clip(int(payload["event_index"]), 0, len(df) - 1))
        row = df.iloc[idx].copy()
    else:
        row = df.iloc[0].copy()

    # Override numeric fields if provided by user sliders
    for col in FLOW_FEATURES:
        if col in payload and payload[col] is not None:
            row[col] = float(payload[col])
    if "target" in payload and payload["target"]:
        row["target"] = str(payload["target"])
        alg, bits = parse_target_crypto_safe(row["target"])
        row["crypto_algorithm"] = alg
        row["key_bits"] = bits

    row_df = pd.DataFrame([row])
    F_all, bounds = build_hybrid_feature_matrix(df.iloc[:400], q_budget=q_budget, backend_fidelity=backend_fidelity)
    F_ev, _ = build_hybrid_feature_matrix(row_df, q_budget=q_budget, backend_fidelity=backend_fidelity, bounds=bounds)

    # Train lightweight detector quickly on cached subset if needed (fast <0.4s)
    clf = HistGradientBoostingClassifier(max_iter=120, max_depth=4, random_state=42).fit(
        F_all[ALL_HYBRID_FEATURES].values, df["binary_label"].iloc[:400].values
    )
    attack_prob = float(clf.predict_proba(F_ev[ALL_HYBRID_FEATURES].values)[0, 1])

    # Quantum Risk scalar from Obj 2 (intrusion_detection.ipynb)
    mm = MinMaxScaler().fit(df[FLOW_FEATURES].values.astype(float))
    x_sc = mm.transform(row_df[FLOW_FEATURES].values.astype(float))
    q_risk = float(quantum_risk_feature_batch(x_sc)[0])

    eff_fid = max(0.5, min(backend_fidelity, fidelity_from_noise(float(row["noise_level"]))))
    qcri_res = compute_qcri(
        str(row["crypto_algorithm"]), int(row["key_bits"]), q_budget=q_budget, backend_fidelity=eff_fid
    )
    pmrs_score = round(100.0 * attack_prob, 1)
    pqc = recommend_pqc_action(str(row["crypto_algorithm"]), int(row["key_bits"]), pmrs_score)

    if attack_prob >= 0.75:
        rl_action = "Action 3: Isolate Node & Trigger Emergency QRKEP Key Rotation"
    elif attack_prob >= 0.5:
        rl_action = "Action 2: Enforce ASOE Adaptive Rate-Limit & Session Refresh"
    elif attack_prob >= 0.25:
        rl_action = "Action 1: Elevate AQDI Telemetry Inspection"
    else:
        rl_action = "Action 0: Nominal Traffic — Continue MDI-QKD Monitoring"

    return {
        "event_id": str(row.get("id", "CUSTOM")),
        "target": str(row["target"]),
        "crypto_algorithm": f"{row['crypto_algorithm']}-{int(row['key_bits'])}",
        "ground_truth_binary": int(row["binary_label"]),
        "ground_truth_attack": str(row["attack_label"]),
        "attack_probability": round(attack_prob, 4),
        "pmrs_score": pmrs_score,
        "quantum_risk_scalar": round(q_risk, 4),
        "rl_defense_action": rl_action,
        "qcri": qcri_res.as_dict(),
        "z_qml": [round(float(F_ev[c].iloc[0]), 4) for c in LATENT_FEATURES],
        "pqc_recommendation": pqc,
    }


def run_cross_dataset_comparison(
    datasets: dict[str, tuple[str, pd.DataFrame]],
    q_budget: int = 4096,
    backend_fidelity: float = 0.99,
    episodes: int = 25,
    qml_epochs: int = 15,
) -> dict:
    """
    Runs Objectives 1-4 across every registered/uploaded dataset and aggregates
    how every model (Actor-Critic RL, Logistic Regression, RF, SVM, GBT, VQC, QCNN,
    QSVM, QCRI, and QFE-XGB) reacts to each dataset.
    """
    from .obj2_rl import run_objective2_simulation

    t0 = time.time()
    dataset_profiles = []
    model_reaction_rows = []
    objective_summary_rows = []
    per_dataset_details = {}

    for ds_id, (ds_label, df) in datasets.items():
        # Sub-sample >4500 rows for bounded UI response time while keeping full fidelity <=4500
        df_run = df if len(df) <= 4500 else df.sample(4500, random_state=42).reset_index(drop=True)
        o1 = run_objective1_simulation(noise_p=float(np.clip(df_run["noise_level"].mean(), 0.0, 0.05)), q_budget=q_budget, df=df_run)
        o2 = run_objective2_simulation(df_run, episodes=episodes, qml_epochs=qml_epochs)
        o3 = run_objective3_simulation(df_run, q_budget=q_budget, backend_fidelity=backend_fidelity)
        o4 = run_objective4_simulation(df_run, q_budget=q_budget, backend_fidelity=backend_fidelity)

        dataset_profiles.append(
            {
                "dataset_id": ds_id,
                "dataset_name": ds_label,
                "rows": int(len(df)),
                "attack_rate_pct": round(float(df["binary_label"].mean() * 100.0), 1),
                "mean_noise": round(float(df["noise_level"].mean()), 4),
                "mean_qubits": round(float(df["qubit_count"].mean()), 1),
                "mean_gate_depth": round(float(df["gate_depth"].mean()), 1),
                "targets_count": int(df["target"].nunique()),
            }
        )

        # Obj 2 models + Obj 4 QFE-XGB holdout reaction
        for m in o2["model_comparison"]:
            model_reaction_rows.append(
                {
                    "dataset_id": ds_id,
                    "dataset_name": ds_label,
                    "model": m["model"],
                    "family": m["family"],
                    "accuracy": m["accuracy"],
                    "f1": m["f1"],
                    "roc_auc": m["roc_auc"],
                    "mcc": m["mcc"],
                }
            )
        model_reaction_rows.append(
            {
                "dataset_id": ds_id,
                "dataset_name": ds_label,
                "model": "QFE-XGB / HQCTC (Obj 4)",
                "family": "Stacked Hybrid (Flow+QCRI+Z_QML)",
                "accuracy": o4["holdout_metrics"]["accuracy"],
                "f1": o4["holdout_metrics"]["f1"],
                "roc_auc": o4["holdout_metrics"]["roc_auc"],
                "mcc": o4["holdout_metrics"]["mcc"],
            }
        )

        qcri_auc = next((d["roc_auc"] for d in o3["event_discrimination"] if "QCRI" in d["measure"]), 0.5)
        flow_inc = o3["incremental_value"][0]["f1"] if o3["incremental_value"] else 0.0
        qcri_inc = o3["incremental_value"][-1]["f1"] if o3["incremental_value"] else 0.0
        top_shap = o4["shap_importance"][0]["feature"] if o4["shap_importance"] else "-"

        objective_summary_rows.append(
            {
                "dataset_id": ds_id,
                "dataset_name": ds_label,
                "obj1_grover_p": o1["selected_grover"]["p_success"],
                "obj2_rl_f1": o2["rl_binary_metrics"]["f1"],
                "obj2_rl_acc": o2["rl_binary_metrics"]["accuracy"],
                "obj3_qcri_auc": qcri_auc,
                "obj3_delta_f1_pp": round((qcri_inc - flow_inc) * 100.0, 2),
                "obj4_qfexgb_f1": o4["holdout_metrics"]["f1"],
                "obj4_alpha": o4["learned_alpha"],
                "obj4_mean_pmrs": o4["pmrs_summary"]["mean_pmrs"],
                "top_shap_feature": top_shap,
            }
        )
        per_dataset_details[ds_id] = {
            "objective1": o1,
            "objective2": o2,
            "objective3": o3,
            "objective4": o4,
        }

    return {
        "dataset_profiles": dataset_profiles,
        "model_reaction": model_reaction_rows,
        "objective_summary": objective_summary_rows,
        "per_dataset_details": per_dataset_details,
        "runtime_sec": round(time.time() - t0, 2),
    }


def parse_target_crypto_safe(target: str) -> tuple[str, int]:
    from .qcri_core import parse_target_crypto

    return parse_target_crypto(target)
