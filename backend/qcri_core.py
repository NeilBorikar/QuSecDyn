"""
qcri_core.py
------------
Core mathematical and quantum simulation primitives shared across Objectives 1-4:
  - Batched 4-qubit state-vector quantum simulator (no Qiskit dependency required)
  - Objective 1: Grover amplitude amplification & Shor order-finding (QPE) with NISQ noise
  - Objective 2: QUSEC-DYN 4-qubit Ry+CNOT risk extractor & VQC/QCNN/QSVM models
  - Objective 3: Quantum Cryptanalytic Risk Index (QCRI = w1*SPTS + w2*GAAG_n + w3*(1-F))
  - Objective 4: PQC Migration Readiness Score (PMRS) & NIST FIPS 203/204/205 recommendations
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from fractions import Fraction

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Dataset Schema & Loader (QuSecDyn_QOSL_dataset1.csv)
# ---------------------------------------------------------------------------
FLOW_FEATURES = [
    "qubit_count",
    "gate_depth",
    "measurement_error_rate",
    "noise_level",
    "cpu_time_sim_sec",
    "dataset_payload_size_kb",
    "grover_iterations",
    "shor_cycle_count",
    "model_confidence_before",
    "model_confidence_after",
    "success_prob",
]
CLASSES = ["No_Attack", "Grover", "Shor", "Quantum_Adversarial"]


def parse_target_crypto(target: str) -> tuple[str, int]:
    t = str(target)
    m = re.search(r"RSA[_-]?(\d+)", t, re.I)
    if m:
        return "RSA", int(m.group(1))
    m = re.search(r"ECDSA[_-]?(\d+)", t, re.I)
    if m:
        return "ECDSA", int(m.group(1))
    m = re.search(r"ECDH[_-]?(\d+)", t, re.I)
    if m:
        return "ECDH", int(m.group(1))
    m = re.search(r"(\d+)\s*bit", t, re.I)
    if m:
        # Password / symmetric key assets (64, 128, 192, 256-bit)
        return "AES", int(m.group(1))
    return "AIMODEL", 256


def normalize_dataframe_schema(df_raw: pd.DataFrame, dataset_name: str = "uploaded.csv") -> pd.DataFrame:
    """
    Flexible schema adapter supporting:
      1) QuSecDyn_QOSL_dataset1.csv (binary = detected_by_QML_AQDI, multi = attack_type)
      2) Hospital / QCRISP telemetry CSVs (crypto_algorithm, key_bits, asset, attack_type)
      3) Custom / general network IDS CSVs (auto-detects numeric features & binary/multi labels)
    """
    df = df_raw.copy()
    df.columns = [str(c).strip() for c in df.columns]

    # Tolerate variant column spellings from paper/notebooks
    rename_map: dict[str, str] = {}
    for c in df.columns:
        lc = c.lower()
        if lc == "dataset_payload_size" and "dataset_payload_size_kb" not in df.columns:
            rename_map[c] = "dataset_payload_size_kb"
        elif lc.startswith("measurement_error") and "measurement_error_rate" not in df.columns:
            rename_map[c] = "measurement_error_rate"
        elif lc.startswith("model_confidence_b") and "model_confidence_before" not in df.columns:
            rename_map[c] = "model_confidence_before"
        elif lc.startswith("model_confidence_a") and "model_confidence_after" not in df.columns:
            rename_map[c] = "model_confidence_after"
    if rename_map:
        df = df.rename(columns=rename_map)

    # Map missing FLOW_FEATURES from available numeric columns so custom CSVs work seamlessly
    missing_flow = [c for c in FLOW_FEATURES if c not in df.columns]
    if missing_flow:
        numeric_candidates = [
            c
            for c in df.select_dtypes(include=[np.number]).columns
            if c not in {"id", "binary_label", "detected_by_QML_AQDI", "detected_by_classic_IDS", "key_bits"}
        ]
        avail_idx = 0
        for col in missing_flow:
            if len(missing_flow) >= 6 and avail_idx < len(numeric_candidates):
                df[col] = pd.to_numeric(df[numeric_candidates[avail_idx]], errors="coerce").fillna(0.0)
                avail_idx += 1
            else:
                df[col] = 0.0

    for c in FLOW_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    # Detect binary & multiclass labels cleanly
    has_qml_flag = "detected_by_QML_AQDI" in df.columns
    has_classic_flag = "detected_by_classic_IDS" in df.columns

    if "attack_type" in df.columns:
        raw_attack = df["attack_type"].fillna("No_Attack").astype(str)
    elif "attack_cat" in df.columns:
        raw_attack = df["attack_cat"].fillna("Normal").astype(str)
    elif "label" in df.columns and not pd.api.types.is_numeric_dtype(df["label"]):
        raw_attack = df["label"].fillna("Normal").astype(str)
    elif "class" in df.columns:
        raw_attack = df["class"].fillna("Normal").astype(str)
    else:
        raw_attack = pd.Series(["Unknown_Traffic"] * len(df), index=df.index)

    if has_qml_flag:
        bin_lbl = pd.to_numeric(df["detected_by_QML_AQDI"], errors="coerce").fillna(0).astype(int)
        multi_lbl = np.where(bin_lbl == 1, raw_attack, "No_Attack")
    elif "attack_type" in df.columns:
        benign_tokens = {"no_attack", "normal", "benign", "none", "0"}
        bin_lbl = (~raw_attack.str.lower().isin(benign_tokens)).astype(int)
        multi_lbl = np.where(bin_lbl == 1, raw_attack, "No_Attack")
    elif "label" in df.columns:
        bin_lbl = (pd.to_numeric(df["label"], errors="coerce").fillna(0) > 0).astype(int)
        multi_lbl = np.where(bin_lbl == 1, raw_attack, "No_Attack")
    else:
        # Synthesize balanced risk target from quantum risk scalar if totally unlabelled
        bin_lbl = (df["noise_level"] > df["noise_level"].median()).astype(int)
        multi_lbl = np.where(bin_lbl == 1, "Elevated_Risk", "No_Attack")

    # Guard against single-class datasets
    if len(np.unique(bin_lbl)) < 2 and len(df) >= 10:
        med = df[FLOW_FEATURES[0]].median()
        bin_lbl = (df[FLOW_FEATURES[0]] > med).astype(int)

    df["raw_attack_type"] = raw_attack
    df["detected_by_QML_AQDI"] = bin_lbl.astype(int)
    df["has_classic_ids_col"] = bool(has_classic_flag)
    df["detected_by_classic_IDS"] = (
        pd.to_numeric(df["detected_by_classic_IDS"], errors="coerce").fillna(0).astype(int)
        if has_classic_flag
        else np.zeros(len(df), dtype=int)
    )
    df["binary_label"] = bin_lbl.astype(int)
    df["attack_label"] = pd.Series(multi_lbl, index=df.index).astype(str)

    # Target & Cryptographic metadata
    if "target" not in df.columns:
        df["target"] = df["asset"].astype(str) if "asset" in df.columns else "Network_Flow_Node"
    df["target"] = df["target"].fillna("Network_Flow_Node").astype(str)
    df["asset"] = df["asset"].astype(str) if "asset" in df.columns else df["target"]

    if "crypto_algorithm" in df.columns and "key_bits" in df.columns:
        df["crypto_algorithm"] = df["crypto_algorithm"].fillna("AES").astype(str).str.upper()
        df["key_bits"] = pd.to_numeric(df["key_bits"], errors="coerce").fillna(128).astype(int)
    else:
        parsed = df["target"].apply(parse_target_crypto)
        df["crypto_algorithm"] = [p[0] for p in parsed]
        df["key_bits"] = [p[1] for p in parsed]

    if "id" not in df.columns:
        df["id"] = [f"EV_{i + 1:05d}" for i in range(len(df))]
    df.attrs["dataset_name"] = dataset_name
    return df


def load_qusecdyn_dataset(csv_path: str) -> pd.DataFrame:
    df_raw = pd.read_csv(csv_path)
    return normalize_dataframe_schema(df_raw, dataset_name=csv_path.split("\\")[-1].split("/")[-1])


def generate_hospital_telemetry_dataset(n: int = 2400, seed: int = 42, q_budget: int = 4096) -> pd.DataFrame:
    """
    Hospital / Clinical IoMT Telemetry dataset adapted from QCRISP_MedShield.ipynb
    across 14 healthcare IT & medical-device assets.
    """
    assets = [
        ("PACS / DICOM Imaging Archive", "RSA", 2048),
        ("EHR / HIS Clinical Database", "AES", 128),
        ("HL7-FHIR Interoperability API", "ECDSA", 256),
        ("Telemedicine Video Platform", "ECDH", 256),
        ("Infusion Pump Firmware Signing", "RSA", 2048),
        ("Cardiac Implant Programmer", "AES", 128),
        ("Laboratory Information System", "RSA", 3072),
        ("e-Prescription & Pharmacy VPN", "DH", 2048),
        ("Encrypted Backup Archive", "AES", 256),
        ("Patient Portal & Mobile App", "RSA", 2048),
        ("Sepsis Early-Warning AI Model", "AIMODEL", 256),
        ("Radiology AI Triage Model", "AIMODEL", 256),
        ("Insurance / TPA Claims Gateway", "RSA", 4096),
        ("Wearable IoMT Telemetry Hub", "AES", 128),
    ]
    rng = np.random.default_rng(seed)
    traffic = np.array([9, 12, 11, 6, 3, 4, 7, 5, 3, 10, 5, 4, 5, 6], dtype=float)
    traffic /= traffic.sum()
    qcri_asset = np.array([compute_qcri(a, k, q_budget).QCRI for _, a, k in assets])
    asset_idx = rng.choice(len(assets), size=n, p=traffic)

    fams = []
    for _, a, _ in assets:
        if a in {"RSA", "ECDSA", "ECDH", "DH"}:
            fams.append("asym")
        elif a == "AIMODEL":
            fams.append("model")
        else:
            fams.append("sym")
    fams_arr = np.array(fams)

    prop = 0.15 + 2.2 * qcri_asset + np.where(fams_arr == "model", 0.35, 0.0)
    p_att = prop[asset_idx]
    p_att = np.clip(p_att * (0.48 / p_att.mean()), 0.04, 0.94)
    is_att = rng.random(n) < p_att

    attack_type = np.array(["No_Attack"] * n, dtype=object)
    for i in np.where(is_att)[0]:
        f = fams_arr[asset_idx[i]]
        if f == "asym":
            attack_type[i] = "Shor" if rng.random() < 0.85 else "Quantum_Adversarial"
        elif f == "sym":
            attack_type[i] = "Grover" if rng.random() < 0.85 else "Quantum_Adversarial"
        else:
            attack_type[i] = "Quantum_Adversarial" if rng.random() < 0.85 else "Grover"

    stealthy = is_att & (rng.random(n) < 0.14)
    rows = []
    for i in range(n):
        mode = "No_Attack" if (attack_type[i] == "No_Attack" or stealthy[i]) else attack_type[i]
        qc = int(rng.choice([8, 16, 32, 64, 128], p=[0.35, 0.25, 0.2, 0.12, 0.08]))
        depth = rng.normal(145, 55)
        mer = abs(rng.normal(0.018, 0.009))
        noise = abs(rng.normal(0.03, 0.03))
        cpu = abs(rng.lognormal(3.4, 0.85))
        payload = abs(rng.normal(30, 6))
        g_it, s_cyc = 0.0, 0.0
        cb = rng.uniform(0.75, 0.98)
        ca = cb - abs(rng.normal(0.02, 0.03))
        succ = rng.beta(2, 5)
        if mode == "Shor":
            qc = int(rng.choice([32, 64, 128, 256], p=[0.3, 0.35, 0.25, 0.1]))
            depth = rng.normal(235, 50)
            s_cyc = float(rng.choice([1000, 5000, 10000, 20000]))
            cpu *= 1.8
            succ = rng.beta(3, 3)
            noise *= 0.85
        elif mode == "Grover":
            qc = int(rng.choice([16, 32, 64, 128], p=[0.3, 0.35, 0.25, 0.1]))
            depth = rng.normal(205, 45)
            g_it = float(rng.choice([1000, 2838, 100000]))
            cpu *= 1.4
            succ = rng.beta(3, 4)
        elif mode == "Quantum_Adversarial":
            cb = rng.uniform(0.62, 0.97)
            ca = cb - abs(rng.normal(0.35, 0.14))
            depth = rng.normal(185, 55)
            noise *= 1.55
            succ = rng.beta(3, 3)
        rows.append(
            [
                qc,
                max(10.0, depth),
                min(mer, 0.1),
                min(noise, 0.25),
                cpu,
                payload,
                g_it,
                s_cyc,
                round(cb, 3),
                round(max(0.0, ca), 3),
                succ,
            ]
        )
    df = pd.DataFrame(rows, columns=FLOW_FEATURES)
    df["id"] = [f"HOSP_{i + 1:05d}" for i in range(n)]
    df["target"] = [assets[idx][0] for idx in asset_idx]
    df["crypto_algorithm"] = [assets[idx][1] for idx in asset_idx]
    df["key_bits"] = [assets[idx][2] for idx in asset_idx]
    df["attack_type"] = attack_type
    return normalize_dataframe_schema(df, dataset_name="Hospital_IoMT_Telemetry")


def generate_nisq_stress_dataset(base_df: pd.DataFrame, seed: int = 99) -> pd.DataFrame:
    """
    Generates a High-Noise NISQ & Adversarial Stress Variant of QuSecDyn_QOSL_dataset1.csv
    (elevated measurement error, circuit noise, and confidence shift) to test robustness.
    """
    rng = np.random.default_rng(seed)
    df = base_df.copy()
    n = len(df)
    df["noise_level"] = np.clip(df["noise_level"] * 1.9 + rng.uniform(0.01, 0.05, n), 0.0, 0.35)
    df["measurement_error_rate"] = np.clip(df["measurement_error_rate"] * 1.7 + rng.uniform(0.005, 0.02, n), 0.0, 0.18)
    df["gate_depth"] = np.clip(df["gate_depth"] * rng.uniform(1.05, 1.35, n), 10, 800)
    df["success_prob"] = np.clip(df["success_prob"] * rng.uniform(0.75, 0.95, n), 0.0, 1.0)
    # 5% borderline label ambiguity under heavy NISQ noise
    flip = rng.random(n) < 0.05
    df.loc[flip, "detected_by_QML_AQDI"] = 1 - df.loc[flip, "detected_by_QML_AQDI"]
    df.loc[flip, "binary_label"] = df.loc[flip, "detected_by_QML_AQDI"]
    df["attack_label"] = np.where(df["binary_label"] == 1, df["raw_attack_type"], "No_Attack")
    df.attrs["dataset_name"] = "QuSecDyn_NISQ_HighNoise_Stress"
    return df


# ---------------------------------------------------------------------------
# Elementary Quantum StateVector Simulator (NumPy)
# ---------------------------------------------------------------------------
I2 = np.eye(2, dtype=complex)
H2 = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)


def ry_mat(theta: float) -> np.ndarray:
    c, s = math.cos(theta / 2.0), math.sin(theta / 2.0)
    return np.array([[c, -s], [s, c]], dtype=complex)


def p_mat(phi: float) -> np.ndarray:
    return np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)


class StateVector:
    def __init__(self, n_qubits: int):
        self.n = n_qubits
        self.psi = np.zeros(2 ** n_qubits, dtype=complex)
        self.psi[0] = 1.0

    def apply_1q(self, gate: np.ndarray, q: int) -> None:
        psi = self.psi.reshape([2] * self.n)
        axis = self.n - 1 - q
        psi = np.moveaxis(psi, axis, 0)
        psi = np.tensordot(gate, psi, axes=([1], [0]))
        self.psi = np.moveaxis(psi, 0, axis).reshape(-1)

    def cnot(self, c: int, t: int) -> None:
        idx = np.arange(self.psi.size)
        mask = ((idx >> c) & 1) == 1
        flip = idx ^ (1 << t)
        new = self.psi.copy()
        new[idx[mask]] = self.psi[flip[mask]]
        self.psi = new

    def probabilities(self) -> np.ndarray:
        return np.abs(self.psi) ** 2


# ---------------------------------------------------------------------------
# Batched 4-Qubit Quantum Primitives (for QML-IDS & Z_QML Feature Extraction)
# ---------------------------------------------------------------------------
N_Q = 4
DIM_Q = 2 ** N_Q
_IDX_Q = np.arange(DIM_Q)


def _axis_q(q: int, n: int = N_Q) -> int:
    return 1 + (n - 1 - q)


def apply_1q_batch(psi: np.ndarray, gate: np.ndarray, q: int, n: int = N_Q) -> np.ndarray:
    b = psi.shape[0]
    t = psi.reshape((b,) + (2,) * n)
    ax = _axis_q(q, n)
    t = np.moveaxis(t, ax, -1)
    if gate.ndim == 2:
        t = t @ gate.T
    else:
        t = np.einsum("bij,b...j->b...i", gate, t)
    t = np.moveaxis(t, -1, ax)
    return t.reshape(b, -1)


def cnot_batch(psi: np.ndarray, c: int, t: int) -> np.ndarray:
    mask = ((_IDX_Q >> c) & 1) == 1
    flip = _IDX_Q ^ (1 << t)
    out = psi.copy()
    out[:, _IDX_Q[mask]] = psi[:, flip[mask]]
    return out


def ry_batch(theta: np.ndarray) -> np.ndarray:
    c, s = np.cos(theta / 2.0), np.sin(theta / 2.0)
    out = np.zeros((theta.shape[0], 2, 2), dtype=complex)
    out[:, 0, 0] = c
    out[:, 0, 1] = -s
    out[:, 1, 0] = s
    out[:, 1, 1] = c
    return out


def phase_batch(phi: np.ndarray) -> np.ndarray:
    out = np.zeros((phi.shape[0], 2, 2), dtype=complex)
    out[:, 0, 0] = 1.0
    out[:, 1, 1] = np.exp(1j * phi)
    return out


def zz_feature_map_batch(X: np.ndarray, reps: int = 2) -> np.ndarray:
    b = X.shape[0]
    psi = np.zeros((b, DIM_Q), dtype=complex)
    psi[:, 0] = 1.0
    xs = np.pi * X
    for _ in range(reps):
        for q in range(N_Q):
            psi = apply_1q_batch(psi, H2, q)
            psi = apply_1q_batch(psi, phase_batch(2.0 * xs[:, q]), q)
        for i in range(N_Q):
            for j in range(i + 1, N_Q):
                phi = 2.0 * (np.pi - xs[:, i]) * (np.pi - xs[:, j])
                psi = cnot_batch(psi, i, j)
                psi = apply_1q_batch(psi, phase_batch(phi), j)
                psi = cnot_batch(psi, i, j)
    return psi


def expval_z_batch(psi: np.ndarray, q: int) -> np.ndarray:
    p = np.abs(psi) ** 2
    bits = (_IDX_Q >> q) & 1
    return p[:, bits == 0].sum(1) - p[:, bits == 1].sum(1)


def quantum_risk_feature_batch(X_scaled: np.ndarray) -> np.ndarray:
    """
    Exact batched version of intrusion_detection.ipynb's quantum_feature_extractor:
      for i in range(4): qc.ry(pi * state_vector[i], i)
      for i in range(3): qc.cx(i, i+1)
      return |psi[0]|^2
    Note: Since only qubit 0..3 amplitudes affect |psi[0]|^2, computing via
    Ry + linear CNOT chain matches Statevector.from_instruction(qc).data[0] identically.
    """
    b = X_scaled.shape[0]
    x4 = X_scaled[:, :N_Q]
    psi = np.zeros((b, DIM_Q), dtype=complex)
    psi[:, 0] = 1.0
    for q in range(N_Q):
        psi = apply_1q_batch(psi, ry_batch(np.pi * x4[:, q]), q)
    for q in range(N_Q - 1):
        psi = cnot_batch(psi, q, q + 1)
    return np.abs(psi[:, 0]) ** 2


class QuantumLatentExtractor:
    """ZZFeatureMap(reps=2) + RealAmplitudes(reps=2) -> Z_QML in [-1, 1]^4 (batched)."""

    def __init__(self, n_qubits: int = 4, fm_reps: int = 2, ansatz_reps: int = 2, seed: int = 42):
        self.n = n_qubits
        self.fm_reps = fm_reps
        self.ansatz_reps = ansatz_reps
        rng = np.random.default_rng(seed)
        self.theta = rng.uniform(0.0, 2.0 * np.pi, size=(ansatz_reps + 1, n_qubits))

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)[:, : self.n]
        psi = zz_feature_map_batch(X, reps=self.fm_reps)
        for layer in range(self.ansatz_reps):
            for q in range(self.n):
                psi = apply_1q_batch(psi, ry_mat(float(self.theta[layer, q])), q)
            for q in range(self.n - 1):
                psi = cnot_batch(psi, q, q + 1)
        for q in range(self.n):
            psi = apply_1q_batch(psi, ry_mat(float(self.theta[-1, q])), q)
        return np.column_stack([expval_z_batch(psi, q) for q in range(self.n)])


# ---------------------------------------------------------------------------
# Objective 1: Grover Search & Shor Order-Finding Simulators
# ---------------------------------------------------------------------------
@dataclass
class GroverResult:
    n_qubits: int
    search_space: int
    marked: int
    iterations: int
    depth: int
    gates: int
    noise_p: float
    p_success: float
    p_classical: float
    gaag: float
    log2_gaag: float
    distribution: np.ndarray


def grover_search(
    n_qubits: int = 4,
    marked: int | None = None,
    noise_p: float = 0.0,
    iterations: int | None = None,
) -> GroverResult:
    N = 2 ** n_qubits
    if marked is None:
        marked = int("101".ljust(n_qubits, "0")[:n_qubits], 2) % N
    if iterations is None:
        iterations = max(1, int(math.floor(math.pi / 4.0 * math.sqrt(N))))
    sv = StateVector(n_qubits)
    for q in range(n_qubits):
        sv.apply_1q(H2, q)
    for _ in range(iterations):
        sv.psi[marked] *= -1
        mean = sv.psi.mean()
        sv.psi = 2.0 * mean - sv.psi
    ideal = sv.probabilities()
    gates = n_qubits + iterations * (6 * n_qubits + 4)
    depth = 1 + iterations * (2 * n_qubits + 4)
    p_eff = 1.0 - (1.0 - noise_p) ** (gates / max(n_qubits, 1))
    dist = (1.0 - p_eff) * ideal + p_eff / N
    p_success = float(dist[marked])
    p_classical = 1.0 / N
    gaag = p_success / p_classical
    return GroverResult(
        n_qubits=n_qubits,
        search_space=N,
        marked=marked,
        iterations=iterations,
        depth=depth,
        gates=gates,
        noise_p=noise_p,
        p_success=p_success,
        p_classical=p_classical,
        gaag=gaag,
        log2_gaag=math.log2(max(gaag, 1e-12)),
        distribution=dist,
    )


def _classical_order(a: int, N: int) -> int:
    r, x = 1, a % N
    while x != 1:
        x = (x * a) % N
        r += 1
    return r


@dataclass
class ShorResult:
    N: int
    a: int
    period: int
    found_period: int
    factors: tuple
    counting_qubits: int
    work_qubits: int
    qubits: int
    depth: int
    gates: int
    noise_p: float
    p_correct_period: float
    distribution: np.ndarray


def shor_order_finding(
    N: int = 15,
    a: int | None = None,
    noise_p: float = 0.0,
    counting_qubits: int | None = None,
    seed: int = 7,
) -> ShorResult:
    rng = np.random.default_rng(seed)
    if a is None:
        for cand in range(2, N):
            if math.gcd(cand, N) == 1 and _classical_order(cand, N) % 2 == 0:
                a = cand
                break
        if a is None:
            for cand in range(2, N):
                if math.gcd(cand, N) == 1:
                    a = cand
                    break
    r_true = _classical_order(a, N)
    m = counting_qubits or 2 * math.ceil(math.log2(N))
    w = math.ceil(math.log2(N))
    M = 2 ** m
    amp = np.zeros((M, 2 ** w), dtype=complex)
    for k in range(M):
        amp[k, pow(a, k, N)] = 1.0 / math.sqrt(M)
    # Fast exact inverse-QFT via FFT (F_inv[j, k] = exp(-2j*pi*j*k/M)/sqrt(M))
    amp = np.fft.fft(amp, axis=0) / math.sqrt(M)
    probs = np.sum(np.abs(amp) ** 2, axis=1)
    gates = m * (m + 1) // 2 + m * (2 * w * w)
    depth = m * (2 * w + 2) + m
    p_eff = 1.0 - (1.0 - noise_p) ** (gates / max(m + w, 1))
    probs = (1.0 - p_eff) * probs + p_eff / M
    probs = probs / probs.sum()
    p_ok = 0.0
    for k, pk in enumerate(probs):
        if Fraction(k, M).limit_denominator(N).denominator == r_true:
            p_ok += float(pk)
    shots = rng.choice(M, size=64, p=probs)
    found = 0
    for k in shots:
        r = Fraction(int(k), M).limit_denominator(N).denominator
        if r and pow(a, r, N) == 1:
            found = r
            break
    factors: tuple = ()
    if found and found % 2 == 0:
        x = pow(a, found // 2, N)
        f1, f2 = math.gcd(x - 1, N), math.gcd(x + 1, N)
        if 1 < f1 < N:
            factors = (f1, N // f1)
        elif 1 < f2 < N:
            factors = (f2, N // f2)
    return ShorResult(
        N=N,
        a=a,
        period=r_true,
        found_period=found,
        factors=factors,
        counting_qubits=m,
        work_qubits=w,
        qubits=m + w,
        depth=depth,
        gates=gates,
        noise_p=noise_p,
        p_correct_period=float(p_ok),
        distribution=probs,
    )


# ---------------------------------------------------------------------------
# Objective 3: Quantum Cryptanalytic Risk Index (QCRI)
# ---------------------------------------------------------------------------
LAMBDA = 0.80
W1, W2, W3 = 0.45, 0.35, 0.20
NMAX_BITS = 8192
POST_QUANTUM_TARGET_BITS = 128

ASYMMETRIC = {"RSA", "ECDSA", "ECDH", "DH", "DSA"}
SYMMETRIC = {"AES", "3DES", "CHACHA20", "SHA256", "SHA1", "SHA384", "HMAC", "AIMODEL"}
ECC_TO_RSA_BITS = {160: 1024, 224: 2048, 256: 3072, 384: 7680, 521: 15360}


def logical_qubits_needed(alg: str, key_bits: int) -> int:
    alg = alg.upper()
    if alg in {"ECDSA", "ECDH"}:
        return 9 * key_bits + 2 * math.ceil(math.log2(max(key_bits, 2))) + 10
    return 2 * key_bits + 3


def spts(alg: str, key_bits: int, q_budget: int, period: float | None = None, p_period: float = 1.0) -> float:
    alg = alg.upper()
    if alg not in ASYMMETRIC:
        return 0.0
    rsa_bits = ECC_TO_RSA_BITS.get(key_bits, key_bits) if alg in {"ECDSA", "ECDH"} else key_bits
    key_factor = min(1.0, rsa_bits / NMAX_BITS)
    r = period if period is not None else max(2.0, key_bits / 2.0)
    period_factor = (1.0 - math.exp(-LAMBDA * r)) * p_period
    qubit_factor = min(1.0, q_budget / max(logical_qubits_needed(alg, key_bits), 1))
    raw = (key_factor ** 0.25) * period_factor * qubit_factor
    return float(np.clip(raw, 0.0, 1.0))


def grover_trait(alg: str, key_bits: int, p_success: float = 1.0) -> tuple[float, float]:
    alg = alg.upper()
    if alg not in SYMMETRIC:
        return 0.0, 0.0
    n = max(int(key_bits), 0)
    if alg == "AIMODEL" and n == 0:
        n = 256
    log2_gaag = math.log2(max(p_success, 1e-9)) + n / 2.0
    s_eff = n - log2_gaag
    trait = float(np.clip(1.0 - s_eff / POST_QUANTUM_TARGET_BITS, 0.0, 1.0))
    return log2_gaag, trait


@dataclass
class QCRIResult:
    algorithm: str
    key_bits: int
    q_budget: int
    backend_fidelity: float
    q_needed: int
    SPTS: float
    log2_GAAG: float
    GAAG_n: float
    NISQ_penalty: float
    QCRI: float

    def as_dict(self) -> dict:
        return asdict(self)


def compute_qcri(
    alg: str,
    key_bits: int,
    q_budget: int = 4096,
    backend_fidelity: float = 0.99,
    p_shor: float = 1.0,
    p_grover: float = 1.0,
    period: float | None = None,
    weights: tuple[float, float, float] = (W1, W2, W3),
) -> QCRIResult:
    w1, w2, w3 = weights
    s = spts(alg, key_bits, q_budget, period, p_shor)
    lg, g = grover_trait(alg, key_bits, p_grover)
    pen = float(np.clip(1.0 - backend_fidelity, 0.0, 1.0))
    q = w1 * s + w2 * g + w3 * pen
    qn = logical_qubits_needed(alg, key_bits) if alg.upper() in ASYMMETRIC else 0
    return QCRIResult(
        algorithm=alg.upper(),
        key_bits=int(key_bits),
        q_budget=int(q_budget),
        backend_fidelity=float(backend_fidelity),
        q_needed=qn,
        SPTS=round(s, 4),
        log2_GAAG=round(lg, 4),
        GAAG_n=round(g, 4),
        NISQ_penalty=round(pen, 4),
        QCRI=round(float(np.clip(q, 0.0, 1.0)), 4),
    )


def fidelity_from_noise(p: float) -> float:
    pts_x = np.array([-6.0, -3.0, -2.0, -1.0])
    pts_pen = np.array([0.05, 0.14, 0.50, 0.95])
    lp = -6.0 if p <= 0 else max(-6.0, math.log10(p))
    pen = float(np.interp(lp, pts_x, pts_pen))
    return 1.0 - pen


# ---------------------------------------------------------------------------
# Objective 4: PMRS & PQC Migration Recommendations
# ---------------------------------------------------------------------------
def pmrs_class_label(score: float) -> str:
    if score < 25.0:
        return "Low"
    if score < 50.0:
        return "Moderate"
    if score < 75.0:
        return "High"
    return "Critical"


def recommend_pqc_action(alg: str, key_bits: int, pmrs_score: float) -> dict:
    alg_u = alg.upper()
    if alg_u in {"RSA", "DH"}:
        replacement = "ML-KEM-768 / ML-KEM-1024 (NIST FIPS 203)"
        rationale = "Broken in polynomial time by Shor's QPE period-finding; migrate key transport/establishment."
    elif alg_u in {"ECDSA", "DSA"}:
        replacement = "ML-DSA-65 / SLH-DSA (NIST FIPS 204 / 205)"
        rationale = "Elliptic-curve/discrete-log signatures vulnerable to Shor's algorithm."
    elif alg_u == "ECDH":
        replacement = "ML-KEM-768 Hybrid (X25519 + ML-KEM-768)"
        rationale = "Harvest-now-decrypt-later exposure on ECDH ephemeral key exchange."
    elif alg_u == "AIMODEL":
        replacement = "QRKEP + ML-DSA-65 Signed Model Weights + Adversarial Hardening"
        rationale = "ML model integrity targeted by Quantum Adversarial perturbations; enforce PQC attestation."
    elif alg_u in {"AES"} and key_bits < 256:
        replacement = "AES-256-GCM + ML-KEM-768 Key Wrapping"
        rationale = f"Grover quadratic speedup halves {key_bits}-bit classical security to ~{key_bits // 2} PQ bits (<128)."
    else:
        replacement = "AES-256-GCM (Quantum-Safe >=128 PQ bits)"
        rationale = "Retain 256-bit symmetric key; monitor Grover depth & maintain QRKEP key refresh."

    if pmrs_score >= 75:
        urgency = "Immediate PQC Cutover & QRKEP Key Rotation"
    elif pmrs_score >= 50:
        urgency = "Priority Dual-Stack PQC Migration (Sprint Queue)"
    elif pmrs_score >= 25:
        urgency = "Scheduled Transition & Continuous AQDI Monitoring"
    else:
        urgency = "Maintain Baseline QRKEP + Periodic Re-audit"

    return {
        "risk_band": pmrs_class_label(pmrs_score),
        "recommended_pqc": replacement,
        "urgency": urgency,
        "rationale": rationale,
    }
