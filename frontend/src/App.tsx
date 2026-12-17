import React, { useEffect, useState } from 'react';
import {
  Activity,
  Cpu,
  Database,
  Layers,
  Loader2,
  Lock,
  Play,
  Shield,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import {
  fetchHealth,
  getBackendMode,
  runAllObjectives,
  runObjective1,
  runObjective2,
  runObjective3,
  runObjective4,
  type BackendMode,
} from './api/client';
import type {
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

type TabId = 'overview' | 'obj1' | 'obj2' | 'obj3' | 'obj4' | 'analyzer';

export function App() {
  const [tab, setTab] = useState<TabId>('overview');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendMode, setBackendMode] = useState<BackendMode>('live');
  const [error, setError] = useState<string | null>(null);

  const [obj1Data, setObj1Data] = useState<Objective1Response | null>(null);
  const [obj2Data, setObj2Data] = useState<Objective2Response | null>(null);
  const [obj3Data, setObj3Data] = useState<Objective3Response | null>(null);
  const [obj4Data, setObj4Data] = useState<Objective4Response | null>(null);

  const [loadingMap, setLoadingMap] = useState<Record<string, boolean>>({});

  // Interactive parameters
  const [obj1Params, setObj1Params] = useState({
    grover_qubits: 4,
    shor_N: 15,
    noise_p: 0.001,
    q_budget: 4096,
  });
  const [obj2Params, setObj2Params] = useState({ episodes: 35, qml_epochs: 20 });
  const [qParams, setQParams] = useState({ q_budget: 4096, backend_fidelity: 0.99 });

  useEffect(() => {
    fetchHealth()
      .then((res) => {
        setHealth(res.data);
        setBackendMode(res.mode);
      })
      .catch((e) => setError(e instanceof Error ? e.message : String(e)));
  }, []);

  const setBusy = (key: string, val: boolean) =>
    setLoadingMap((prev) => ({ ...prev, [key]: val }));

  const handleRunObj1 = async () => {
    setError(null);
    setBusy('obj1', true);
    try {
      setObj1Data(await runObjective1(obj1Params));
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
      setObj2Data(await runObjective2(obj2Params));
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
      setObj3Data(await runObjective3(qParams));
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
      setObj4Data(await runObjective4(qParams));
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
        ...qParams,
        ...obj2Params,
      });
      setObj1Data(res.objective1);
      setObj2Data(res.objective2);
      setObj3Data(res.objective3);
      setObj4Data(res.objective4);
      setBackendMode(getBackendMode());
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy('all', false);
    }
  };

  const navItems: Array<{ id: TabId; label: string; icon: React.ReactNode; done?: boolean }> = [
    { id: 'overview', label: 'How Our Model Works', icon: <Layers size={16} /> },
    { id: 'obj1', label: 'Obj 1 · Grover & Shor Sim', icon: <Cpu size={16} />, done: Boolean(obj1Data) },
    { id: 'obj2', label: 'Obj 2 · QUSEC-DYN IDS', icon: <ShieldAlert size={16} />, done: Boolean(obj2Data) },
    { id: 'obj3', label: 'Obj 3 · QCRI Risk Model', icon: <Lock size={16} />, done: Boolean(obj3Data) },
    { id: 'obj4', label: 'Obj 4 · QFE-XGB & PMRS', icon: <Sparkles size={16} />, done: Boolean(obj4Data) },
    { id: 'analyzer', label: 'Live Event Analyzer', icon: <Activity size={16} /> },
  ];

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
                Objectives 1–4 Simulation &amp; Post-Quantum Migration Analytics · Dataset:{' '}
                <span className="mono">QuSecDyn_QOSL_dataset1.csv</span>
              </p>
            </div>
          </div>

          <div className="header-actions">
            <span className="pill-status">
              <Database size={14} />
              {health
                ? `${health.total_events.toLocaleString()} Events · ${
                    backendMode === 'live' ? 'Live Python API' : 'Vercel Snapshot + Client Quantum Mode'
                  }`
                : 'Connecting API...'}
            </span>
            <button
              className="btn btn-ocean-light"
              onClick={handleRunAll}
              disabled={Boolean(loadingMap.all)}
            >
              {loadingMap.all ? <Loader2 size={16} className="spin" /> : <Play size={16} />}
              {loadingMap.all ? 'Running All Objectives...' : 'Run Full Pipeline (Obj 1–4)'}
            </button>
          </div>
        </div>
      </header>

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

        {health && tab === 'overview' && (
          <div className="grid-4" style={{ marginBottom: 18 }}>
            <div className="kpi-card">
              <div className="kpi-label">QuSecDyn Dataset</div>
              <div className="kpi-value">{health.total_events.toLocaleString()}</div>
              <div className="kpi-sub">
                {health.attack_events.toLocaleString()} active attacks · {health.benign_events.toLocaleString()} normal
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Grover Vectors</div>
              <div className="kpi-value">{health.class_counts.Grover ?? 0}</div>
              <div className="kpi-sub">Symmetric password/AES targets (64–256 bit)</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Shor Vectors</div>
              <div className="kpi-value">{health.class_counts.Shor ?? 0}</div>
              <div className="kpi-sub">Asymmetric RSA-1024 / 2048 / 3072 targets</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Quantum Adversarial</div>
              <div className="kpi-value">{health.class_counts.Quantum_Adversarial ?? 0}</div>
              <div className="kpi-sub">MalwareDetectorX, IDS_Model, TrafficClassifier</div>
            </div>
          </div>
        )}

        {tab === 'overview' && <ArchitectureView onJumpTab={(t) => setTab(t as TabId)} />}

        {tab === 'obj1' && (
          <Objective1View
            data={obj1Data}
            loading={Boolean(loadingMap.obj1)}
            params={obj1Params}
            setParams={setObj1Params}
            onRun={handleRunObj1}
          />
        )}

        {tab === 'obj2' && (
          <Objective2View
            data={obj2Data}
            loading={Boolean(loadingMap.obj2)}
            params={obj2Params}
            setParams={setObj2Params}
            onRun={handleRunObj2}
          />
        )}

        {tab === 'obj3' && (
          <Objective3View
            data={obj3Data}
            loading={Boolean(loadingMap.obj3)}
            params={qParams}
            setParams={setQParams}
            onRun={handleRunObj3}
          />
        )}

        {tab === 'obj4' && (
          <Objective4View
            data={obj4Data}
            loading={Boolean(loadingMap.obj4)}
            params={qParams}
            setParams={setQParams}
            onRun={handleRunObj4}
          />
        )}

        {tab === 'analyzer' && health && (
          <LiveAnalyzerView samples={health.sample_events} targets={health.targets} />
        )}
      </main>

      <footer className="footer-note">
        QUSEC-DYN &amp; QFE-XGB Interactive Simulation Lab · Minimal Flask API + React TypeScript · Warm Beige &amp; Ocean Blue Theme
      </footer>
    </div>
  );
}

export default App;
