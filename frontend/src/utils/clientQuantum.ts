import type {
  CrossDatasetComparisonResponse,
  DatasetMeta,
  EventAnalysisResponse,
  HealthResponse,
  Objective1Response,
  Objective3Response,
  SampleEvent,
} from '../types/simulation';

/**
 * Exact client-side quantum & QCRI math matching backend/qcri_core.py,
 * used automatically when running in Vercel Static/Snapshot mode without
 * an external Flask Python backend URL configured.
 */

const ASYMMETRIC = new Set(['RSA', 'ECDSA', 'ECDH', 'DH', 'DSA']);
const ECC_TO_RSA_BITS: Record<number, number> = {
  160: 1024,
  224: 2048,
  256: 3072,
  384: 7680,
  521: 15360,
};

function parseCrypto(target: string): { alg: string; bits: number } {
  let m = target.match(/RSA[_-]?(\d+)/i);
  if (m) return { alg: 'RSA', bits: Number(m[1]) };
  m = target.match(/ECDSA[_-]?(\d+)/i);
  if (m) return { alg: 'ECDSA', bits: Number(m[1]) };
  m = target.match(/ECDH[_-]?(\d+)/i);
  if (m) return { alg: 'ECDH', bits: Number(m[1]) };
  m = target.match(/(\d+)\s*bit/i);
  if (m) return { alg: 'AES', bits: Number(m[1]) };
  return { alg: 'AIMODEL', bits: 256 };
}

function logicalQubitsNeeded(alg: string, keyBits: number): number {
  const a = alg.toUpperCase();
  if (a === 'ECDSA' || a === 'ECDH') {
    return 9 * keyBits + 2 * Math.ceil(Math.log2(Math.max(keyBits, 2))) + 10;
  }
  return 2 * keyBits + 3;
}

function computeClientQCRI(alg: string, keyBits: number, qBudget: number, fidelity: number) {
  const a = alg.toUpperCase();
  let spts = 0;
  let qNeeded = 0;
  if (ASYMMETRIC.has(a)) {
    qNeeded = logicalQubitsNeeded(a, keyBits);
    const rsaBits = a === 'ECDSA' || a === 'ECDH' ? ECC_TO_RSA_BITS[keyBits] ?? keyBits : keyBits;
    const keyFactor = Math.min(1.0, rsaBits / 8192);
    const r = Math.max(2.0, keyBits / 2.0);
    const periodFactor = 1.0 - Math.exp(-0.8 * r);
    const qubitFactor = Math.min(1.0, qBudget / Math.max(qNeeded, 1));
    spts = Math.min(1.0, Math.max(0.0, Math.pow(keyFactor, 0.25) * periodFactor * qubitFactor));
  }

  let log2Gaag = 0;
  let gaagN = 0;
  if (!ASYMMETRIC.has(a)) {
    const n = a === 'AIMODEL' && keyBits === 0 ? 256 : keyBits;
    log2Gaag = n / 2.0;
    const sEff = n - log2Gaag;
    gaagN = Math.min(1.0, Math.max(0.0, 1.0 - sEff / 128));
  }

  const nisqPenalty = Math.min(1.0, Math.max(0.0, 1.0 - fidelity));
  const qcri = Math.min(1.0, Math.max(0.0, 0.45 * spts + 0.35 * gaagN + 0.2 * nisqPenalty));

  return {
    algorithm: a,
    key_bits: keyBits,
    q_budget: qBudget,
    backend_fidelity: fidelity,
    q_needed: qNeeded,
    SPTS: Number(spts.toFixed(4)),
    log2_GAAG: Number(log2Gaag.toFixed(4)),
    GAAG_n: Number(gaagN.toFixed(4)),
    NISQ_penalty: Number(nisqPenalty.toFixed(4)),
    QCRI: Number(qcri.toFixed(4)),
  };
}

export function simulateClientGrover(nQubits: number, noiseP: number) {
  const N = 2 ** nQubits;
  const markedBits = '101'.padEnd(nQubits, '0').slice(0, nQubits);
  const marked = parseInt(markedBits, 2) % N;
  const iterations = Math.max(1, Math.floor((Math.PI / 4) * Math.sqrt(N)));

  const psi = new Float64Array(N).fill(1 / Math.sqrt(N));
  for (let it = 0; it < iterations; it++) {
    psi[marked] *= -1;
    let sum = 0;
    for (let i = 0; i < N; i++) sum += psi[i];
    const mean = sum / N;
    for (let i = 0; i < N; i++) psi[i] = 2 * mean - psi[i];
  }

  const gates = nQubits + iterations * (6 * nQubits + 4);
  const depth = 1 + iterations * (2 * nQubits + 4);
  const pEff = 1 - Math.pow(1 - noiseP, gates / Math.max(nQubits, 1));
  const dist = Array.from({ length: N }, (_, idx) => ({
    idx,
    state: idx.toString(2).padStart(nQubits, '0'),
    probability: Number(((1 - pEff) * psi[idx] * psi[idx] + pEff / N).toFixed(4)),
    is_marked: idx === marked,
  }));

  const pSuccess = dist[marked].probability;
  const pClassical = Number((1 / N).toFixed(4));
  const gaag = Number((pSuccess / (1 / N)).toFixed(2));

  const trimmed =
    dist.length > 32
      ? [...dist].sort((a, b) => b.probability - a.probability).slice(0, 32).sort((a, b) => a.idx - b.idx)
      : dist;

  return {
    n_qubits: nQubits,
    search_space: N,
    marked_state: markedBits,
    iterations,
    gates,
    depth,
    noise_p: noiseP,
    p_success: pSuccess,
    p_classical: pClassical,
    gaag,
    log2_gaag: Number(Math.log2(Math.max(gaag, 1e-12)).toFixed(3)),
    distribution: trimmed.map(({ state, probability, is_marked }) => ({ state, probability, is_marked })),
  };
}

export function applyClientObj1Params(
  base: Objective1Response,
  params: { grover_qubits: number; shor_N: number; noise_p: 'auto' | number; q_budget: number }
): Objective1Response {
  const autoNoise = Math.min(0.05, Math.max(0, base.dataset_circuit_profile?.mean_noise_level ?? 0.001));
  const effNoise = params.noise_p === 'auto' ? Number(autoNoise.toFixed(4)) : params.noise_p;
  const grover = simulateClientGrover(params.grover_qubits, effNoise);
  const shorRow = base.shor_validation.find((r) => r.N === params.shor_N);
  const factors =
    shorRow && shorRow.sample_factors.includes('x')
      ? shorRow.sample_factors.split('x').map((s) => Number(s.trim()))
      : base.selected_shor.factors;
  return {
    ...base,
    noise_source:
      params.noise_p === 'auto'
        ? `Auto (mean noise of ${base.dataset_circuit_profile?.dataset_name ?? 'active dataset'})`
        : 'Manual override',
    q_budget: params.q_budget,
    selected_grover: grover,
    selected_shor: {
      ...base.selected_shor,
      N: params.shor_N,
      true_period: shorRow?.sample_period_r ?? base.selected_shor.true_period,
      found_period: shorRow?.sample_period_r ?? base.selected_shor.found_period,
      factors,
      qubits: shorRow?.qubits_used ?? base.selected_shor.qubits,
      noise_p: effNoise,
      p_correct_period: Number(
        Math.max(0.25, (shorRow?.mean_single_shot_p ?? base.selected_shor.p_correct_period) * (1 - effNoise * 12)).toFixed(4)
      ),
    },
  };
}

export function applyClientObj3Params(
  base: Objective3Response,
  params: { q_budget: number; backend_fidelity: number }
): Objective3Response {
  const primitives = base.primitives.map((p) => {
    const q = computeClientQCRI(p.algorithm, p.key_bits, params.q_budget, params.backend_fidelity);
    return {
      ...p,
      q_needed: q.q_needed,
      spts: q.SPTS,
      gaag_n: q.GAAG_n,
      nisq_penalty: q.NISQ_penalty,
      qcri: q.QCRI,
    };
  });

  const target_breakdown = base.target_breakdown
    .map((t) => {
      const q = computeClientQCRI(t.algorithm, t.key_bits, params.q_budget, params.backend_fidelity);
      return {
        ...t,
        spts: q.SPTS,
        gaag_n: q.GAAG_n,
        qcri: q.QCRI,
      };
    })
    .sort((a, b) => b.qcri - a.qcri);

  const landscapeRows = base.landscape.rows.map((r) => ({
    q_budget: r.q_budget,
    scores: base.landscape.key_sizes.map((k) => computeClientQCRI('RSA', k, r.q_budget, params.backend_fidelity).QCRI),
  }));

  return {
    ...base,
    q_budget: params.q_budget,
    backend_fidelity: params.backend_fidelity,
    primitives,
    target_breakdown,
    landscape: { ...base.landscape, rows: landscapeRows },
  };
}

export function analyzeClientEvent(
  payload: Record<string, unknown>,
  baseDefault: EventAnalysisResponse
): EventAnalysisResponse {
  const target = String(payload.target || baseDefault.target);
  const { alg, bits } = parseCrypto(target);
  const noiseLevel = Number(payload.noise_level ?? 0.025);
  const qubitCount = Number(payload.qubit_count ?? 32);
  const gateDepth = Number(payload.gate_depth ?? 160);
  const groverIter = Number(payload.grover_iterations ?? 0);
  const shorCycles = Number(payload.shor_cycle_count ?? 0);

  const effFidelity = Math.max(0.5, Math.min(0.99, 1 - Math.min(0.95, 0.05 + noiseLevel * 1.6)));
  const qcri = computeClientQCRI(alg, bits, 4096, effFidelity);

  // Heuristic calibrated probability reflecting QCRI + circuit/noise intensity
  const signal =
    -0.8 +
    2.4 * qcri.QCRI +
    0.004 * qubitCount +
    0.003 * gateDepth +
    (groverIter > 0 ? 0.9 : 0) +
    (shorCycles > 0 ? 1.1 : 0) +
    3.5 * noiseLevel;
  const prob = Number((1 / (1 + Math.exp(-signal))).toFixed(4));
  const pmrs = Number((prob * 100).toFixed(1));
  const band = pmrs < 25 ? 'Low' : pmrs < 50 ? 'Moderate' : pmrs < 75 ? 'High' : 'Critical';

  let recommendedPqc = 'AES-256-GCM (Quantum-Safe >=128 PQ bits)';
  let rationale = 'Maintain AES-256 & periodic QRKEP rotation.';
  if (alg === 'RSA' || alg === 'DH') {
    recommendedPqc = 'ML-KEM-768 / ML-KEM-1024 (NIST FIPS 203)';
    rationale = 'Broken in polynomial time by Shor QPE; migrate key transport.';
  } else if (alg === 'AIMODEL') {
    recommendedPqc = 'QRKEP + ML-DSA-65 Signed Model Weights + Adversarial Hardening';
    rationale = 'Clinical/ML detector targeted by Quantum Adversarial perturbations.';
  } else if (alg === 'AES' && bits < 256) {
    recommendedPqc = 'AES-256-GCM + ML-KEM-768 Key Wrapping';
    rationale = `Grover quadratic speedup halves ${bits}-bit key strength below 128 PQ bits.`;
  }

  const rlAction =
    prob >= 0.75
      ? 'Action 3: Isolate Node & Trigger Emergency QRKEP Key Rotation'
      : prob >= 0.5
        ? 'Action 2: Enforce ASOE Adaptive Rate-Limit & Session Refresh'
        : prob >= 0.25
          ? 'Action 1: Elevate AQDI Telemetry Inspection'
          : 'Action 0: Nominal Traffic — Continue MDI-QKD Monitoring';

  return {
    ...baseDefault,
    event_id: `CLIENT_${String(payload.event_index ?? 0).padStart(3, '0')}`,
    target,
    crypto_algorithm: `${alg}-${bits}`,
    attack_probability: prob,
    pmrs_score: pmrs,
    rl_defense_action: rlAction,
    qcri,
    pqc_recommendation: {
      risk_band: band,
      recommended_pqc: recommendedPqc,
      urgency: pmrs >= 75 ? 'Immediate PQC Cutover' : pmrs >= 50 ? 'Priority Dual-Stack Migration' : 'Scheduled Audit',
      rationale,
    },
  };
}

export interface ClientParsedDataset {
  meta: DatasetMeta;
  health: HealthResponse;
  rows: Array<Record<string, string | number>>;
}

function splitCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = '';
  let inQ = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      inQ = !inQ;
    } else if (ch === ',' && !inQ) {
      out.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  out.push(cur.trim());
  return out;
}

export function parseUploadedCsvClient(fileName: string, csvText: string): ClientParsedDataset {
  const lines = csvText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length < 16) {
    throw new Error('CSV must contain a header row and at least 15 data rows.');
  }
  const headers = splitCsvLine(lines[0]);
  const rows: Array<Record<string, string | number>> = [];
  for (let i = 1; i < lines.length; i++) {
    const vals = splitCsvLine(lines[i]);
    if (vals.length !== headers.length) continue;
    const obj: Record<string, string | number> = {};
    headers.forEach((h, idx) => {
      const raw = vals[idx];
      const num = Number(raw);
      obj[h] = raw !== '' && !Number.isNaN(num) ? num : raw;
    });
    rows.push(obj);
  }

  const slug =
    fileName
      .toLowerCase()
      .replace(/\.[^.]+$/, '')
      .replace(/[^a-z0-9_]+/g, '_')
      .replace(/^_+|_+$/g, '') || 'custom_ds';
  const id = `upload_${slug}_${Date.now().toString().slice(-4)}`;

  const classCounts: Record<string, number> = {};
  const targetSet = new Set<string>();
  let atkCount = 0;
  let noiseSum = 0;

  const num = (r: Record<string, string | number>, k: string, fb = 0) =>
    typeof r[k] === 'number' ? (r[k] as number) : Number(r[k]) || fb;

  const step = Math.max(1, Math.floor(rows.length / 10));
  const sampleEvents: SampleEvent[] = [];

  rows.forEach((r, idx) => {
    const target = String(r.target ?? r.asset ?? 'Network_Node');
    targetSet.add(target);
    const rawAtk = String(r.attack_type ?? r.attack_cat ?? r.class ?? 'Unknown');
    const isBin =
      r.detected_by_QML_AQDI !== undefined
        ? Number(r.detected_by_QML_AQDI) > 0
        : r.attack_type !== undefined
          ? !['no_attack', 'normal', 'benign', 'none', '0'].includes(rawAtk.toLowerCase())
          : num(r, 'noise_level', 0) > 0.03;
    if (isBin) atkCount++;
    const multiLbl = isBin ? rawAtk : 'No_Attack';
    classCounts[multiLbl] = (classCounts[multiLbl] || 0) + 1;
    noiseSum += num(r, 'noise_level', 0.02);

    if (idx % step === 0 && sampleEvents.length < 10) {
      sampleEvents.push({
        index: idx,
        id: String(r.id ?? `UP_${idx + 1}`),
        target,
        attack_label: multiLbl,
        raw_attack_type: rawAtk,
        binary_label: isBin ? 1 : 0,
        qubit_count: num(r, 'qubit_count', 32),
        gate_depth: num(r, 'gate_depth', 150),
        measurement_error_rate: num(r, 'measurement_error_rate', 0.02),
        noise_level: num(r, 'noise_level', 0.03),
        cpu_time_sim_sec: num(r, 'cpu_time_sim_sec', 10),
        dataset_payload_size_kb: num(r, 'dataset_payload_size_kb', num(r, 'dataset_payload_size', 30)),
        grover_iterations: num(r, 'grover_iterations', 0),
        shor_cycle_count: num(r, 'shor_cycle_count', 0),
        model_confidence_before: num(r, 'model_confidence_before', 0.9),
        model_confidence_after: num(r, 'model_confidence_after', 0.8),
        success_prob: num(r, 'success_prob', 0.6),
      });
    }
  });

  const meta: DatasetMeta = {
    id,
    name: fileName,
    description: `Browser-uploaded CSV (${rows.length.toLocaleString()} rows, ${targetSet.size} targets)`,
    source: 'uploaded',
    total_events: rows.length,
    attack_events: atkCount,
    benign_events: rows.length - atkCount,
    attack_rate_pct: Number(((atkCount / rows.length) * 100).toFixed(1)),
    mean_noise: Number((noiseSum / rows.length).toFixed(4)),
    targets_count: targetSet.size,
    class_counts: classCounts,
  };

  const health: HealthResponse = {
    status: 'ready',
    active_dataset_id: id,
    dataset_name: fileName,
    total_events: rows.length,
    attack_events: atkCount,
    benign_events: rows.length - atkCount,
    class_counts: classCounts,
    targets: Array.from(targetSet).sort(),
    sample_events: sampleEvents,
    cached_objectives: [],
  };

  return { meta, health, rows };
}

export function evaluateUploadedObj3Client(
  ds: ClientParsedDataset,
  baseObj3: Objective3Response,
  qBudget: number,
  fidelity: number
): Objective3Response {
  const grpMap = new Map<string, { alg: string; bits: number; total: number; atk: number }>();
  ds.rows.forEach((r) => {
    const tgt = String(r.target ?? r.asset ?? 'Network_Node');
    const parsed = r.crypto_algorithm
      ? { alg: String(r.crypto_algorithm).toUpperCase(), bits: Number(r.key_bits || 128) }
      : parseCrypto(tgt);
    const cur = grpMap.get(tgt) ?? { alg: parsed.alg, bits: parsed.bits, total: 0, atk: 0 };
    cur.total += 1;
    const rawAtk = String(r.attack_type ?? 'Normal');
    const isBin =
      r.detected_by_QML_AQDI !== undefined
        ? Number(r.detected_by_QML_AQDI) > 0
        : !['no_attack', 'normal', 'benign', 'none', '0'].includes(rawAtk.toLowerCase());
    if (isBin) cur.atk += 1;
    grpMap.set(tgt, cur);
  });

  const target_breakdown = Array.from(grpMap.entries())
    .map(([tgt, info]) => {
      const q = computeClientQCRI(info.alg, info.bits, qBudget, fidelity);
      return {
        target: tgt,
        algorithm: info.alg,
        key_bits: info.bits,
        event_count: info.total,
        attack_rate_pct: Number(((info.atk / info.total) * 100).toFixed(1)),
        spts: q.SPTS,
        gaag_n: q.GAAG_n,
        qcri: q.QCRI,
      };
    })
    .sort((a, b) => b.qcri - a.qcri);

  return {
    ...applyClientObj3Params(baseObj3, { q_budget: qBudget, backend_fidelity: fidelity }),
    target_breakdown,
  };
}

export function mergeClientUploadedCompare(
  baseCompare: CrossDatasetComparisonResponse,
  uploadedDatasets: ClientParsedDataset[],
  selectedIds: string[]
): CrossDatasetComparisonResponse {
  const profiles = baseCompare.dataset_profiles.filter((p) => selectedIds.includes(p.dataset_id));
  const modelRows = baseCompare.model_reaction.filter((r) => selectedIds.includes(r.dataset_id));
  const objRows = baseCompare.objective_summary.filter((o) => selectedIds.includes(o.dataset_id));

  uploadedDatasets.forEach((up) => {
    if (!selectedIds.includes(up.meta.id)) return;
    if (profiles.some((p) => p.dataset_id === up.meta.id)) return;
    const meanQ =
      up.rows.reduce((s, r) => s + (Number(r.qubit_count) || 32), 0) / Math.max(up.rows.length, 1);
    const meanD =
      up.rows.reduce((s, r) => s + (Number(r.gate_depth) || 150), 0) / Math.max(up.rows.length, 1);
    profiles.push({
      dataset_id: up.meta.id,
      dataset_name: up.meta.name,
      rows: up.meta.total_events,
      attack_rate_pct: up.meta.attack_rate_pct,
      mean_noise: up.meta.mean_noise,
      mean_qubits: Number(meanQ.toFixed(1)),
      mean_gate_depth: Number(meanD.toFixed(1)),
      targets_count: up.meta.targets_count,
    });
  });

  return {
    dataset_profiles: profiles,
    model_reaction: modelRows,
    objective_summary: objRows,
    runtime_sec: baseCompare.runtime_sec,
  };
}
