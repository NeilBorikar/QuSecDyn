import type {
  CrossDatasetComparisonResponse,
  DatasetMeta,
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
  evaluateUploadedObj3Client,
  mergeClientUploadedCompare,
  parseUploadedCsvClient,
  type ClientParsedDataset,
} from '../utils/clientQuantum';

const RAW_API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim().replace(/\/$/, '');
const API_BASE = RAW_API_BASE
  ? RAW_API_BASE.endsWith('/api')
    ? RAW_API_BASE
    : `${RAW_API_BASE}/api`
  : '/api';

export type BackendMode = 'live' | 'snapshot';
let currentMode: BackendMode = 'live';
const clientUploadedRegistry = new Map<string, ClientParsedDataset>();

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
  const ct = res.headers.get('content-type') || '';
  if (!res.ok || !ct.includes('application/json')) {
    throw new Error(`API ${path} unavailable (${res.status})`);
  }
  currentMode = 'live';
  return (await res.json()) as T;
}

function resolveSnapshotPrefix(datasetId: string): string {
  if (['qusecdyn', 'hospital_iomt', 'nisq_stress'].includes(datasetId)) {
    return `${datasetId}_`;
  }
  return 'qusecdyn_';
}

export async function fetchHealth(datasetId = 'qusecdyn'): Promise<{ data: HealthResponse; mode: BackendMode }> {
  try {
    const res = await fetch(`${API_BASE}/health?dataset_id=${encodeURIComponent(datasetId)}`);
    const ct = res.headers.get('content-type') || '';
    if (res.ok && ct.includes('application/json')) {
      currentMode = 'live';
      return { data: (await res.json()) as HealthResponse, mode: 'live' };
    }
  } catch {
    // Fallback to pre-verified static snapshots when hosted statically on Vercel
  }

  const uploaded = clientUploadedRegistry.get(datasetId);
  const baseHealth = await fetchSnapshot<HealthResponse>(
    ['qusecdyn', 'hospital_iomt', 'nisq_stress'].includes(datasetId) ? `health_${datasetId}` : 'health'
  );
  const baseDatasets = baseHealth.datasets ?? [];
  const allDatasets = [...baseDatasets, ...Array.from(clientUploadedRegistry.values()).map((u) => u.meta)];
  if (uploaded) {
    return {
      data: { ...uploaded.health, datasets: allDatasets },
      mode: 'snapshot',
    };
  }
  return {
    data: { ...baseHealth, datasets: allDatasets },
    mode: 'snapshot',
  };
}

export async function uploadDatasetFile(file: File): Promise<{ uploaded: DatasetMeta; datasets: DatasetMeta[] }> {
  const csvText = await file.text();
  try {
    const formData = new FormData();
    formData.append('file', file);
    const res = await fetch(`${API_BASE}/dataset/upload`, {
      method: 'POST',
      body: formData,
    });
    const ct = res.headers.get('content-type') || '';
    if (res.ok && ct.includes('application/json')) {
      currentMode = 'live';
      return (await res.json()) as { uploaded: DatasetMeta; datasets: DatasetMeta[] };
    }
  } catch {
    // Browser-only CSV fallback in Vercel mode
  }

  const parsed = parseUploadedCsvClient(file.name, csvText);
  clientUploadedRegistry.set(parsed.meta.id, parsed);
  const { data } = await fetchHealth('qusecdyn');
  return {
    uploaded: parsed.meta,
    datasets: data.datasets ?? [parsed.meta],
  };
}

export async function runObjective1(params: {
  dataset_id: string;
  grover_qubits: number;
  shor_N: number;
  noise_p: 'auto' | number;
  q_budget: number;
}): Promise<Objective1Response> {
  try {
    return await postJson<Objective1Response>('/run/objective1', params);
  } catch {
    const snap = await fetchSnapshot<Objective1Response>(`${resolveSnapshotPrefix(params.dataset_id)}objective1`);
    return applyClientObj1Params(snap, params);
  }
}

export async function runObjective2(params: {
  dataset_id: string;
  episodes: number;
  qml_epochs: number;
}): Promise<Objective2Response> {
  try {
    return await postJson<Objective2Response>('/run/objective2', params);
  } catch {
    return await fetchSnapshot<Objective2Response>(`${resolveSnapshotPrefix(params.dataset_id)}objective2`);
  }
}

export async function runObjective3(params: {
  dataset_id: string;
  q_budget: number;
  backend_fidelity: number;
}): Promise<Objective3Response> {
  try {
    return await postJson<Objective3Response>('/run/objective3', params);
  } catch {
    const snap = await fetchSnapshot<Objective3Response>(`${resolveSnapshotPrefix(params.dataset_id)}objective3`);
    const uploaded = clientUploadedRegistry.get(params.dataset_id);
    if (uploaded) {
      return evaluateUploadedObj3Client(uploaded, snap, params.q_budget, params.backend_fidelity);
    }
    return applyClientObj3Params(snap, params);
  }
}

export async function runObjective4(params: {
  dataset_id: string;
  q_budget: number;
  backend_fidelity: number;
}): Promise<Objective4Response> {
  try {
    return await postJson<Objective4Response>('/run/objective4', params);
  } catch {
    return await fetchSnapshot<Objective4Response>(`${resolveSnapshotPrefix(params.dataset_id)}objective4`);
  }
}

export async function runAllObjectives(params: {
  dataset_id: string;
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
      runObjective1({
        dataset_id: params.dataset_id,
        grover_qubits: 4,
        shor_N: 15,
        noise_p: 'auto',
        q_budget: params.q_budget,
      }),
      runObjective2({ dataset_id: params.dataset_id, episodes: params.episodes, qml_epochs: params.qml_epochs }),
      runObjective3({ dataset_id: params.dataset_id, q_budget: params.q_budget, backend_fidelity: params.backend_fidelity }),
      runObjective4({ dataset_id: params.dataset_id, q_budget: params.q_budget, backend_fidelity: params.backend_fidelity }),
    ]);
    return { objective1, objective2, objective3, objective4 };
  }
}

export async function runCrossDatasetComparison(params: {
  dataset_ids: string[];
  q_budget?: number;
  backend_fidelity?: number;
  episodes?: number;
  qml_epochs?: number;
}): Promise<CrossDatasetComparisonResponse> {
  try {
    return await postJson<CrossDatasetComparisonResponse>('/run/compare', params);
  } catch {
    const baseCompare = await fetchSnapshot<CrossDatasetComparisonResponse>('compare');
    return mergeClientUploadedCompare(
      baseCompare,
      Array.from(clientUploadedRegistry.values()),
      params.dataset_ids
    );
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
