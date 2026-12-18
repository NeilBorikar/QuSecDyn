import React, { useState } from 'react';
import { Activity, Loader2, ShieldAlert } from 'lucide-react';
import type { EventAnalysisResponse, SampleEvent } from '../types/simulation';
import { analyzeSingleEvent } from '../api/client';
import { PMRSGauge } from './Charts';

export const LiveAnalyzerView: React.FC<{
  datasetId: string;
  samples: SampleEvent[];
  targets: string[];
}> = ({ datasetId, samples, targets }) => {
  const initial = samples[0];
  const [selectedIdx, setSelectedIdx] = useState<number>(initial ? initial.index : 0);
  const [target, setTarget] = useState<string>(initial ? initial.target : targets[0] || 'RSA_2048bit');
  const [qubitCount, setQubitCount] = useState<number>(initial ? initial.qubit_count : 32);
  const [gateDepth, setGateDepth] = useState<number>(initial ? initial.gate_depth : 161);
  const [noiseLevel, setNoiseLevel] = useState<number>(initial ? initial.noise_level : 0.025);
  const [groverIter, setGroverIter] = useState<number>(initial ? initial.grover_iterations : 2838);
  const [shorCycles, setShorCycles] = useState<number>(initial ? initial.shor_cycle_count : 0);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<EventAnalysisResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);

  React.useEffect(() => {
    const first = samples[0];
    if (first) {
      setSelectedIdx(first.index);
      setTarget(first.target);
      setQubitCount(first.qubit_count);
      setGateDepth(first.gate_depth);
      setNoiseLevel(first.noise_level);
      setGroverIter(first.grover_iterations);
      setShorCycles(first.shor_cycle_count);
      setResult(null);
    }
  }, [datasetId, samples]);

  const handleSelectSample = (idx: number) => {
    setSelectedIdx(idx);
    const ev = samples.find((s) => s.index === idx);
    if (ev) {
      setTarget(ev.target);
      setQubitCount(ev.qubit_count);
      setGateDepth(ev.gate_depth);
      setNoiseLevel(ev.noise_level);
      setGroverIter(ev.grover_iterations);
      setShorCycles(ev.shor_cycle_count);
    }
  };

  const handleAnalyze = async () => {
    setLoading(true);
    setErr(null);
    try {
      const res = await analyzeSingleEvent({
        dataset_id: datasetId,
        event_index: selectedIdx,
        target,
        qubit_count: qubitCount,
        gate_depth: gateDepth,
        noise_level: noiseLevel,
        grover_iterations: groverIter,
        shor_cycle_count: shorCycles,
      });
      setResult(res);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <div className="obj-hero">
        <div>
          <h2>Interactive Live Telemetry Analyzer (QUSEC-DYN + QCRI + QFE-XGB)</h2>
          <p>
            Pick any recorded event from <span className="mono">QuSecDyn_QOSL_dataset1.csv</span> or adjust
            quantum circuit parameters to inspect real-time AQDI threat probability, Actor-Critic defense action,
            QCRI breakdown, Z_QML latent coordinates, and PMRS PQC recommendation.
          </p>
        </div>
        <button className="btn btn-ocean" onClick={handleAnalyze} disabled={loading}>
          {loading ? <Loader2 size={16} className="spin" /> : <Activity size={16} />}
          {loading ? 'Analyzing Event...' : 'Analyze Event'}
        </button>
      </div>

      {err && <div className="error-banner">{err}</div>}

      <div className="controls-bar">
        <div className="field" style={{ minWidth: 230 }}>
          <label>Dataset Preset Event</label>
          <select value={selectedIdx} onChange={(e) => handleSelectSample(Number(e.target.value))}>
            {samples.map((s) => (
              <option key={s.index} value={s.index}>
                {s.id} · {s.target} ({s.attack_label})
              </option>
            ))}
          </select>
        </div>
        <div className="field" style={{ minWidth: 190 }}>
          <label>Target Cryptosystem / Asset</label>
          <select value={target} onChange={(e) => setTarget(e.target.value)}>
            {targets.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label>Qubits: {qubitCount}</label>
          <input type="range" min={4} max={256} step={4} value={qubitCount} onChange={(e) => setQubitCount(Number(e.target.value))} />
        </div>
        <div className="field">
          <label>Gate Depth: {gateDepth}</label>
          <input type="range" min={10} max={500} step={5} value={gateDepth} onChange={(e) => setGateDepth(Number(e.target.value))} />
        </div>
        <div className="field">
          <label>Noise Level: {noiseLevel.toFixed(3)}</label>
          <input type="range" min={0} max={0.25} step={0.005} value={noiseLevel} onChange={(e) => setNoiseLevel(Number(e.target.value))} />
        </div>
        <div className="field">
          <label>Grover Iterations</label>
          <input type="number" value={groverIter} onChange={(e) => setGroverIter(Number(e.target.value))} />
        </div>
        <div className="field">
          <label>Shor Cycles</label>
          <input type="number" value={shorCycles} onChange={(e) => setShorCycles(Number(e.target.value))} />
        </div>
      </div>

      {!result ? (
        <div className="card callout-info">
          Select a sample event or customize parameters, then click <strong>Analyze Event</strong> to run live inference across all modules.
        </div>
      ) : (
        <div className="grid-2">
          <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div className="card-header">
              <h4 className="card-title">
                <ShieldAlert size={18} color="#006994" /> Real-Time Threat &amp; PMRS Risk Assessment ({result.event_id})
              </h4>
              <span className="badge badge-ocean">{result.crypto_algorithm}</span>
            </div>
            <PMRSGauge score={result.pmrs_score} riskBand={result.pqc_recommendation.risk_band} />
            <div className="callout-info">
              <strong>RL Policy Decision (ASOE):</strong> {result.rl_defense_action}
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, fontSize: '0.84rem' }}>
              <div>
                <strong>Attack Probability:</strong> <span className="mono">{(result.attack_probability * 100).toFixed(2)}%</span>
              </div>
              <div>
                <strong>4-Qubit Quantum Risk:</strong> <span className="mono">{result.quantum_risk_scalar.toFixed(4)}</span>
              </div>
              <div>
                <strong>Dataset Label:</strong> <span className="mono">{result.ground_truth_attack}</span>
              </div>
              <div>
                <strong>Target Asset:</strong> <span className="mono">{result.target}</span>
              </div>
            </div>
          </div>

          <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div className="card-header">
              <h4 className="card-title">QCRI Decomposition &amp; NIST PQC Recommendation</h4>
            </div>
            <div className="grid-2" style={{ gap: 10 }}>
              <div className="kpi-card">
                <div className="kpi-label">Composite QCRI</div>
                <div className="kpi-value">{result.qcri.QCRI.toFixed(4)}</div>
                <div className="kpi-sub">SPTS {result.qcri.SPTS} · GAAG_n {result.qcri.GAAG_n}</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">NISQ Penalty</div>
                <div className="kpi-value">{result.qcri.NISQ_penalty.toFixed(4)}</div>
                <div className="kpi-sub">Effective fidelity {result.qcri.backend_fidelity.toFixed(3)}</div>
              </div>
            </div>
            <div style={{ fontSize: '0.84rem' }}>
              <strong>4-Qubit Latent State Z_QML:</strong>{' '}
              <span className="mono">[{result.z_qml.map((z) => z.toFixed(3)).join(', ')}]</span>
            </div>
            <div style={{ background: '#faf6ee', border: '1px solid #dfd5c3', borderRadius: 10, padding: '12px 14px' }}>
              <div style={{ fontSize: '0.78rem', fontWeight: 800, color: '#006994', textTransform: 'uppercase' }}>
                Recommended NIST PQC Action
              </div>
              <div style={{ fontWeight: 700, fontSize: '0.96rem', color: '#064463', marginTop: 4 }}>
                {result.pqc_recommendation.recommended_pqc}
              </div>
              <div style={{ fontSize: '0.83rem', color: '#43576b', marginTop: 4 }}>
                {result.pqc_recommendation.urgency} — {result.pqc_recommendation.rationale}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
