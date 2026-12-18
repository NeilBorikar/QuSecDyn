import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  Cpu,
  Database,
  GitCompare,
  Layers,
  Loader2,
  Lock,
  Play,
  Shield,
  ShieldAlert,
  Sparkles,
  Upload,
} from 'lucide-react';
import {
  fetchHealth,
  getBackendMode,
  runAllObjectives,
  runCrossDatasetComparison,
  runObjective1,
  runObjective2,
  runObjective3,
  runObjective4,
  uploadDatasetFile,
  type BackendMode,
} from './api/client';
import type {
  CrossDatasetComparisonResponse,
  DatasetMeta,
  HealthResponse,
  Objective1Response,
  Objective2Response,
  Objective3Response,
  Objective4Response,
} from './types/simulation';
import { ArchitectureView } from './components/ArchitectureView';
import {
  Objective1View,
  Objective2View,
  Objective3View,
  Objective4View,
} from './components/ObjectiveViews';
import { LiveAnalyzerView } from './components/LiveAnalyzerView';
import { CrossDatasetView } from './components/CrossDatasetView';

type TabId = 'overview' | 'compare' | 'obj1' | 'obj2' | 'obj3' | 'obj4' | 'analyzer';

interface DatasetRunCache {
  obj1?: Objective1Response;
  obj2?: Objective2Response;
  obj3?: Objective3Response;
  obj4?: Objective4Response;
}

export function App() {
  const [tab, setTab] = useState<TabId>('overview');
  const [activeDatasetId, setActiveDatasetId] = useState<string>('qusecdyn');
  const [datasets, setDatasets] = useState<DatasetMeta[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendMode, setBackendMode] = useState<BackendMode>('live');
  const [error, setError] = useState<string | null>(null);
  const [uploadMsg, setUploadMsg] = useState<string | null>(null);

  const [resultsByDataset, setResultsByDataset] = useState<Record<string, DatasetRunCache>>({});
  const [compareData, setCompareData] = useState<CrossDatasetComparisonResponse | null>(null);
  const [loadingMap, setLoadingMap] = useState<Record<string, boolean>>({});
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Interactive parameters
  const [obj1Params, setObj1Params] = useState<{
    grover_qubits: number;
    shor_N: number;
    noise_p: 'auto' | number;
    q_budget: number;
  }>({
    grover_qubits: 4,
    shor_N: 15,
    noise_p: 'auto',
    q_budget: 4096,
  });
  const [obj2Params, setObj2Params] = useState({ episodes: 35, qml_epochs: 20 });
  const [qParams, setQParams] = useState({ q_budget: 4096, backend_fidelity: 0.99 });

  const loadHealthForDataset = async (dsId: string) => {
    try {
      const res = await fetchHealth(dsId);
      setHealth(res.data);
      setBackendMode(res.mode);
      if (res.data.datasets && res.data.datasets.length > 0) {
        setDatasets(res.data.datasets);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  useEffect(() => {
    loadHealthForDataset(activeDatasetId);
  }, [activeDatasetId]);

  const setBusy = (key: string, val: boolean) =>
    setLoadingMap((prev) => ({ ...prev, [key]: val }));

  const patchDatasetResult = (dsId: string, patch: Partial<DatasetRunCache>) => {
    setResultsByDataset((prev) => ({
      ...prev,
      [dsId]: { ...prev[dsId], ...patch },
    }));
  };

  const currentCache = resultsByDataset[activeDatasetId] || {};

  const handleUploadFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setError(null);
    setUploadMsg(null);
    setBusy('upload', true);
    try {
      const res = await uploadDatasetFile(file);
      setDatasets(res.datasets);
      setActiveDatasetId(res.uploaded.id);
      setBackendMode(getBackendMode());
      setUploadMsg(
        `Loaded "${res.uploaded.name}" (${res.uploaded.total_events.toLocaleString()} events, ${res.uploaded.attack_rate_pct}% attack rate). Run any Objective or Compare Datasets below.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy('upload', false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleRunObj1 = async () => {
    setError(null);
    setBusy('obj1', true);
    try {
      const r = await runObjective1({ dataset_id: activeDatasetId, ...obj1Params });
      patchDatasetResult(activeDatasetId, { obj1: r });
      setBackendMode(getBackendMode());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy('obj1', false);
    }
  };

  const handleRunObj2 = async () => {
    setError(null);
    setBusy('obj2', true);
    try {
      const r = await runObjective2({ dataset_id: activeDatasetId, ...obj2Params });
      patchDatasetResult(activeDatasetId, { obj2: r });
      setBackendMode(getBackendMode());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy('obj2', false);
    }
  };

  const handleRunObj3 = async () => {
    setError(null);
    setBusy('obj3', true);
    try {
      const r = await runObjective3({ dataset_id: activeDatasetId, ...qParams });
      patchDatasetResult(activeDatasetId, { obj3: r });
      setBackendMode(getBackendMode());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy('obj3', false);
    }
  };

  const handleRunObj4 = async () => {
    setError(null);
    setBusy('obj4', true);
    try {
      const r = await runObjective4({ dataset_id: activeDatasetId, ...qParams });
      patchDatasetResult(activeDatasetId, { obj4: r });
      setBackendMode(getBackendMode());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy('obj4', false);
    }
  };

  const handleRunAll = async () => {
    setError(null);
    setBusy('all', true);
    try {
      const res = await runAllObjectives({
        dataset_id: activeDatasetId,
        ...qParams,
        ...obj2Params,
      });
      patchDatasetResult(activeDatasetId, {
        obj1: res.objective1,
        obj2: res.objective2,
        obj3: res.objective3,
        obj4: res.objective4,
      });
      setBackendMode(getBackendMode());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy('all', false);
    }
  };

  const handleRunCompare = async (selectedIds: string[]) => {
    setError(null);
    setBusy('compare', true);
    try {
      const res = await runCrossDatasetComparison({
        dataset_ids: selectedIds,
        ...qParams,
        episodes: Math.min(obj2Params.episodes, 25),
        qml_epochs: Math.min(obj2Params.qml_epochs, 15),
      });
      setCompareData(res);
      setBackendMode(getBackendMode());
      setTab('compare');
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy('compare', false);
    }
  };

  const navItems: Array<{ id: TabId; label: string; icon: React.ReactNode; done?: boolean }> = [
    { id: 'overview', label: 'How Our Model Works', icon: <Layers size={16} /> },
    { id: 'compare', label: 'Cross-Dataset Reaction', icon: <GitCompare size={16} />, done: Boolean(compareData) },
    { id: 'obj1', label: 'Obj 1 · Grover & Shor Sim', icon: <Cpu size={16} />, done: Boolean(currentCache.obj1) },
    { id: 'obj2', label: 'Obj 2 · QUSEC-DYN IDS', icon: <ShieldAlert size={16} />, done: Boolean(currentCache.obj2) },
    { id: 'obj3', label: 'Obj 3 · QCRI Risk Model', icon: <Lock size={16} />, done: Boolean(currentCache.obj3) },
    { id: 'obj4', label: 'Obj 4 · QFE-XGB & PMRS', icon: <Sparkles size={16} />, done: Boolean(currentCache.obj4) },
    { id: 'analyzer', label: 'Live Event Analyzer', icon: <Activity size={16} /> },
  ];

  const activeMeta = datasets.find((d) => d.id === activeDatasetId);

  return (
    <div className="app-shell">
      <header className="top-header">
        <div className="header-inner">
          <div className="brand-title">
            <div className="brand-badge">
              <Shield size={24} />
            </div>
            <div>
              <h1>QUSEC-DYN &amp; QFE-XGB Quantum Security Workbench</h1>
              <p className="brand-subtitle">
                Multi-Dataset Objectives 1–4 Simulation &amp; Model Reaction Lab · Active:{' '}
                <span className="mono">{health?.dataset_name ?? activeDatasetId}</span>
              </p>
            </div>
          </div>

          <div className="header-actions">
            <span className="pill-status">
              <Database size={14} />
              {health
                ? `${health.total_events.toLocaleString()} Events · ${
                    backendMode === 'live' ? 'Live Python API' : 'Vercel Snapshot Mode'
                  }`
                : 'Connecting API...'}
            </span>
            <button
              className="btn btn-ocean-light"
              onClick={handleRunAll}
              disabled={Boolean(loadingMap.all)}
            >
              {loadingMap.all ? <Loader2 size={16} className="spin" /> : <Play size={16} />}
              {loadingMap.all ? 'Running All Objectives...' : 'Run All Objectives (Active)'}
            </button>
          </div>
        </div>
      </header>

      {/* Dataset Switcher + CSV Upload Bar */}
      <div
        style={{
          background: '#efe7d8',
          borderBottom: '1px solid #dfd5c3',
          padding: '10px 28px',
        }}
      >
        <div
          style={{
            maxWidth: 1380,
            margin: '0 auto',
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 12,
          }}
        >
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 10 }}>
            <span style={{ fontSize: '0.82rem', fontWeight: 800, color: '#064463', display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              <Database size={15} color="#006994" /> Active Dataset:
            </span>
            <select
              value={activeDatasetId}
              onChange={(e) => setActiveDatasetId(e.target.value)}
              style={{
                padding: '7px 12px',
                borderRadius: 9,
                border: '1px solid #0284c7',
                background: '#ffffff',
                color: '#064463',
                fontWeight: 700,
                fontSize: '0.86rem',
                minWidth: 260,
              }}
            >
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({d.total_events.toLocaleString()} rows · {d.source})
                </option>
              ))}
            </select>
            {activeMeta && (
              <span style={{ fontSize: '0.8rem', color: '#43576b' }}>
                {activeMeta.attack_rate_pct}% attack · mean noise {activeMeta.mean_noise} · {activeMeta.targets_count} targets
              </span>
            )}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,text/csv"
              style={{ display: 'none' }}
              onChange={handleUploadFile}
            />
            <button
              type="button"
              className="btn btn-ocean-light"
              onClick={() => fileInputRef.current?.click()}
              disabled={Boolean(loadingMap.upload)}
            >
              {loadingMap.upload ? <Loader2 size={15} className="spin" /> : <Upload size={15} />}
              {loadingMap.upload ? 'Uploading CSV...' : 'Upload Dataset (.csv)'}
            </button>
            <button
              type="button"
              className="btn btn-ocean"
              onClick={() =>
                handleRunCompare(datasets.length > 0 ? datasets.map((d) => d.id) : [activeDatasetId])
              }
              disabled={Boolean(loadingMap.compare)}
            >
              {loadingMap.compare ? <Loader2 size={15} className="spin" /> : <GitCompare size={15} />}
              {loadingMap.compare ? 'Comparing Models...' : 'Compare All Datasets'}
            </button>
          </div>
        </div>
      </div>

      <nav className="nav-strip">
        <div className="nav-inner">
          {navItems.map((n) => (
            <button
              key={n.id}
              type="button"
              className={`nav-tab ${tab === n.id ? 'active' : ''} ${n.done ? 'done' : ''}`}
              onClick={() => setTab(n.id)}
            >
              {n.icon}
              <span>{n.label}</span>
              {n.done !== undefined && <span className="tab-dot" title={n.done ? 'Completed' : 'Not run yet'} />}
            </button>
          ))}
        </div>
      </nav>

      <main className="main-content">
        {error && <div className="error-banner">{error}</div>}
        {uploadMsg && (
          <div className="callout-info" style={{ marginBottom: 14 }}>
            {uploadMsg}
          </div>
        )}

        {health && tab === 'overview' && (
          <div className="grid-4" style={{ marginBottom: 18 }}>
            <div className="kpi-card">
              <div className="kpi-label">Active Dataset Rows</div>
              <div className="kpi-value">{health.total_events.toLocaleString()}</div>
              <div className="kpi-sub">
                {health.attack_events.toLocaleString()} active attacks · {health.benign_events.toLocaleString()} normal
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Grover Vectors</div>
              <div className="kpi-value">{health.class_counts.Grover ?? 0}</div>
              <div className="kpi-sub">Symmetric / password-key targets</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Shor Vectors</div>
              <div className="kpi-value">{health.class_counts.Shor ?? 0}</div>
              <div className="kpi-sub">Asymmetric RSA / ECC / DH targets</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Quantum Adversarial / Other</div>
              <div className="kpi-value">
                {Object.entries(health.class_counts)
                  .filter(([k]) => !['Grover', 'Shor', 'No_Attack'].includes(k))
                  .reduce((s, [, v]) => s + v, 0)}
              </div>
              <div className="kpi-sub">{health.targets.length} unique asset targets</div>
            </div>
          </div>
        )}

        {tab === 'overview' && <ArchitectureView onJumpTab={(t) => setTab(t as TabId)} />}

        {tab === 'compare' && (
          <CrossDatasetView
            datasets={datasets}
            data={compareData}
            loading={Boolean(loadingMap.compare)}
            onRunCompare={handleRunCompare}
            onSelectDataset={(dsId) => {
              setActiveDatasetId(dsId);
              setTab('obj2');
            }}
          />
        )}

        {tab === 'obj1' && (
          <Objective1View
            data={currentCache.obj1 ?? null}
            loading={Boolean(loadingMap.obj1)}
            params={obj1Params}
            setParams={setObj1Params}
            onRun={handleRunObj1}
          />
        )}

        {tab === 'obj2' && (
          <Objective2View
            data={currentCache.obj2 ?? null}
            loading={Boolean(loadingMap.obj2)}
            params={obj2Params}
            setParams={setObj2Params}
            onRun={handleRunObj2}
          />
        )}

        {tab === 'obj3' && (
          <Objective3View
            data={currentCache.obj3 ?? null}
            loading={Boolean(loadingMap.obj3)}
            params={qParams}
            setParams={setQParams}
            onRun={handleRunObj3}
          />
        )}

        {tab === 'obj4' && (
          <Objective4View
            data={currentCache.obj4 ?? null}
            loading={Boolean(loadingMap.obj4)}
            params={qParams}
            setParams={setQParams}
            onRun={handleRunObj4}
          />
        )}

        {tab === 'analyzer' && health && (
          <LiveAnalyzerView
            datasetId={activeDatasetId}
            samples={health.sample_events}
            targets={health.targets}
          />
        )}
      </main>

      <footer className="footer-note">
        QUSEC-DYN &amp; QFE-XGB Interactive Multi-Dataset Lab · Minimal Flask API + React TypeScript · Warm Beige &amp; Ocean Blue Theme
      </footer>
    </div>
  );
}

export default App;
