import type {
  EventAnalysisResponse,
  HealthResponse,
  Objective1Response,
  Objective2Response,
  Objective3Response,
  Objective4Response,
} from '../types/simulation';
import {
  analyzeClientEvent,
  applyClientObj1Params,
  applyClientObj3Params,
} from '../utils/clientQuantum';

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') || '/api';

export type BackendMode = 'live' | 'snapshot';
let currentMode: BackendMode = 'live';

export function getBackendMode(): BackendMode {
  return currentMode;
}

async function fetchSnapshot<T>(name: string): Promise<T> {
  const res = await fetch(`/snapshots/${name}.json`);
  if (!res.ok) {
    throw new Error(`Snapshot /snapshots/${name}.json unavailable (${res.status})`);
  }
  currentMode = 'snapshot';
  return (await res.json()) as T;
}

async function postJson<T>(path: string, body: Record<string, unknown> = {}): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw new Error(`API ${path} returned ${res.status}`);
  }
  currentMode = 'live';
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<{ data: HealthResponse; mode: BackendMode }> {
  try {
    const res = await fetch(`${API_BASE}/health`);
    const ct = res.headers.get('content-type') || '';
    if (res.ok && ct.includes('application/json')) {
      currentMode = 'live';
      return { data: (await res.json()) as HealthResponse, mode: 'live' };
    }
  } catch {
    // Fallback to pre-verified static snapshots when hosted statically on Vercel
  }
  const snap = await fetchSnapshot<HealthResponse>('health');
  return { data: snap, mode: 'snapshot' };
}

export async function runObjective1(params: {
  grover_qubits: number;
  shor_N: number;
  noise_p: number;
  q_budget: number;
}): Promise<Objective1Response> {
  try {
    return await postJson<Objective1Response>('/run/objective1', params);
  } catch {
    const snap = await fetchSnapshot<Objective1Response>('objective1');
    return applyClientObj1Params(snap, params);
  }
}

export async function runObjective2(params: {
  episodes: number;
  qml_epochs: number;
}): Promise<Objective2Response> {
  try {
    return await postJson<Objective2Response>('/run/objective2', params);
  } catch {
    return await fetchSnapshot<Objective2Response>('objective2');
  }
}

export async function runObjective3(params: {
  q_budget: number;
  backend_fidelity: number;
}): Promise<Objective3Response> {
  try {
    return await postJson<Objective3Response>('/run/objective3', params);
  } catch {
    const snap = await fetchSnapshot<Objective3Response>('objective3');
    return applyClientObj3Params(snap, params);
  }
}

export async function runObjective4(params: {
  q_budget: number;
  backend_fidelity: number;
}): Promise<Objective4Response> {
  try {
    return await postJson<Objective4Response>('/run/objective4', params);
  } catch {
    return await fetchSnapshot<Objective4Response>('objective4');
  }
}

export async function runAllObjectives(params: {
  q_budget: number;
  backend_fidelity: number;
  episodes: number;
  qml_epochs: number;
}): Promise<{
  objective1: Objective1Response;
  objective2: Objective2Response;
  objective3: Objective3Response;
  objective4: Objective4Response;
}> {
  try {
    return await postJson('/run/all', params);
  } catch {
    const [objective1, objective2, objective3, objective4] = await Promise.all([
      runObjective1({ grover_qubits: 4, shor_N: 15, noise_p: 0.001, q_budget: params.q_budget }),
      runObjective2({ episodes: params.episodes, qml_epochs: params.qml_epochs }),
      runObjective3({ q_budget: params.q_budget, backend_fidelity: params.backend_fidelity }),
      runObjective4({ q_budget: params.q_budget, backend_fidelity: params.backend_fidelity }),
    ]);
    return { objective1, objective2, objective3, objective4 };
  }
}

export async function analyzeSingleEvent(payload: Record<string, unknown>): Promise<EventAnalysisResponse> {
  try {
    return await postJson<EventAnalysisResponse>('/predict/event', payload);
  } catch {
    const snap = await fetchSnapshot<EventAnalysisResponse>('event_default');
    return analyzeClientEvent(payload, snap);
  }
}
