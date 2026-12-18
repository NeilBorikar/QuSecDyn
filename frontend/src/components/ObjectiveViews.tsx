import React from 'react';
import { Play, Loader2, ShieldCheck, Cpu, Lock, BarChart3, CheckCircle, AlertTriangle } from 'lucide-react';
import type {
  Objective1Response,
  Objective2Response,
  Objective3Response,
  Objective4Response,
} from '../types/simulation';
import {
  ConfusionMatrixCard,
  HorizontalBarChart,
  MultiLineChart,
  ProbabilityHistogram,
} from './Charts';

/* =========================================================================
 * OBJECTIVE 1 VIEW (Paper 2 + Grover & Shor Circuit Simulation)
 * ========================================================================= */
export const Objective1View: React.FC<{
  data: Objective1Response | null;
  loading: boolean;
  params: { grover_qubits: number; shor_N: number; noise_p: 'auto' | number; q_budget: number };
  setParams: React.Dispatch<
    React.SetStateAction<{ grover_qubits: number; shor_N: number; noise_p: 'auto' | number; q_budget: number }>
  >;
  onRun: () => void;
}> = ({ data, loading, params, setParams, onRun }) => {
  return (
    <div>
      <div className="obj-hero">
        <div>
          <h2>Objective 1: Resilience Assessment via Shor &amp; Grover Circuit Simulation</h2>
          <p>
            Implements the mathematical modelling &amp; state-vector simulation from <strong>Paper 2</strong>:
            Grover amplitude amplification (oracle + diffusion) and Shor Quantum Phase Estimation + Inverse QFT
            under configurable NISQ depolarising noise.
          </p>
        </div>
        <button className="btn btn-ocean" onClick={onRun} disabled={loading}>
          {loading ? <Loader2 size={16} className="spin" /> : <Play size={16} />}
          {loading ? 'Simulating...' : 'Run Objective 1'}
        </button>
      </div>

      <div className="controls-bar">
        <div className="field">
          <label>Grover Qubits (n)</label>
          <select
            value={params.grover_qubits}
            onChange={(e) => setParams((p) => ({ ...p, grover_qubits: Number(e.target.value) }))}
          >
            {[3, 4, 5, 6].map((n) => (
              <option key={n} value={n}>
                {n} Qubits (N = {2 ** n})
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label>Shor Composite (N)</label>
          <select
            value={params.shor_N}
            onChange={(e) => setParams((p) => ({ ...p, shor_N: Number(e.target.value) }))}
          >
            {[15, 21, 33, 35].map((n) => (
              <option key={n} value={n}>
                N = {n}
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label>Depolarising Noise (p)</label>
          <select
            value={params.noise_p === 'auto' ? 'auto' : String(params.noise_p)}
            onChange={(e) =>
              setParams((p) => ({
                ...p,
                noise_p: e.target.value === 'auto' ? 'auto' : Number(e.target.value),
              }))
            }
          >
            <option value="auto">Auto (from active dataset noise)</option>
            <option value="0">0.000 (Ideal Manual)</option>
            <option value="0.001">0.001 (NISQ Low Manual)</option>
            <option value="0.01">0.010 (NISQ Moderate Manual)</option>
          </select>
        </div>
        <div className="field">
          <label>Adversary Qubit Budget</label>
          <select
            value={params.q_budget}
            onChange={(e) => setParams((p) => ({ ...p, q_budget: Number(e.target.value) }))}
          >
            {[2048, 4096, 8192].map((q) => (
              <option key={q} value={q}>
                {q.toLocaleString()} logical qubits
              </option>
            ))}
          </select>
        </div>
      </div>

      {!data ? (
        <div className="card callout-info">
          Click <strong>Run Objective 1</strong> above to execute the Grover &amp; Shor quantum circuit simulations and chi-square theoretical validation.
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          {data.dataset_circuit_profile && (
            <div className="callout-info" style={{ display: 'flex', flexWrap: 'wrap', gap: 16, justifyContent: 'space-between' }}>
              <span>
                <strong>Active Dataset Circuit Telemetry ({data.dataset_circuit_profile.dataset_name}):</strong>
              </span>
              <span className="mono">
                Mean Qubits: {data.dataset_circuit_profile.mean_qubit_count} · Gate Depth: {data.dataset_circuit_profile.mean_gate_depth} · Noise: {data.dataset_circuit_profile.mean_noise_level} · Mean Success P: {data.dataset_circuit_profile.mean_success_prob}
              </span>
            </div>
          )}
          <div className="grid-4">
            <div className="kpi-card">
              <div className="kpi-label">Grover P(Success)</div>
              <div className="kpi-value">{(data.selected_grover.p_success * 100).toFixed(2)}%</div>
              <div className="kpi-sub">
                n={data.selected_grover.n_qubits} qubits · p={data.selected_grover.noise_p.toFixed(4)} · GAAG={data.selected_grover.gaag}×
                {data.noise_source ? ` · ${data.noise_source}` : ''}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Shor Factors (N={data.selected_shor.N})</div>
              <div className="kpi-value">
                {data.selected_shor.factors.length === 2 ? data.selected_shor.factors.join(' × ') : 'Retry Base'}
              </div>
              <div className="kpi-sub">
                a={data.selected_shor.a}, r={data.selected_shor.true_period} · P(period)={(data.selected_shor.p_correct_period * 100).toFixed(1)}%
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Circuit Resources</div>
              <div className="kpi-value">
                {data.selected_grover.gates} / {data.selected_shor.gates}
              </div>
              <div className="kpi-sub">Gates (Grover / Shor) · Depth {data.selected_grover.depth} / {data.selected_shor.depth}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Noise Impact Test (H1)</div>
              <div className="kpi-value">z = {data.noise_hypothesis.z_statistic}</div>
              <div className="kpi-sub">
                {data.noise_hypothesis.test}: {(data.noise_hypothesis.success_ideal * 100).toFixed(1)}% → {(data.noise_hypothesis.success_noisy * 100).toFixed(1)}%
              </div>
            </div>
          </div>

          <div className="grid-2">
            <ProbabilityHistogram
              title={`Grover Amplitude Amplification (n=${data.selected_grover.n_qubits}, Target |${data.selected_grover.marked_state}⟩)`}
              subtitle="Dark ocean blue bar highlights the oracle-marked target state amplified above uniform 1/2^n."
              bars={data.selected_grover.distribution.map((d) => ({
                label: d.state,
                value: d.probability,
                marked: d.is_marked,
              }))}
            />
            <ProbabilityHistogram
              title={`Shor Inverse-QFT Period Peaks (N=${data.selected_shor.N}, a=${data.selected_shor.a})`}
              subtitle={`Counting register harmonics at k ≈ m·2^t / r (true period r = ${data.selected_shor.true_period}).`}
              bars={data.selected_shor.distribution.map((d) => ({
                label: String(d.state_k),
                value: d.probability,
                marked: d.probability > 0.08,
              }))}
            />
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <div>
                  <h4 className="card-title">
                    <Cpu size={18} color="#006994" /> Paper 2 Benchmark: Shor vs. Grover Implementation (Table I)
                  </h4>
                  <p className="card-desc">Static published reference values from Conference Paper 2 (same across datasets).</p>
                </div>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Parameter</th>
                      <th>Shor Algorithm</th>
                      <th>Grover Algorithm</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.paper2_table.map((r) => (
                      <tr key={r.parameter}>
                        <td style={{ fontWeight: 600 }}>{r.parameter}</td>
                        <td>{r.shor}</td>
                        <td>{r.grover}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <h4 className="card-title">Shor Period &amp; Factor Recovery Across Composites</h4>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Modulus N</th>
                      <th>Valid Bases</th>
                      <th>Qubits</th>
                      <th>Sample Factors</th>
                      <th>Period Recovery</th>
                      <th>Single-Shot P</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.shor_validation.map((r) => (
                      <tr key={r.N}>
                        <td className="mono">{r.N}</td>
                        <td>{r.valid_bases}</td>
                        <td>{r.qubits_used}</td>
                        <td className="mono">{r.sample_factors}</td>
                        <td>{(r.period_recovery_rate * 100).toFixed(1)}%</td>
                        <td>{(r.mean_single_shot_p * 100).toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <h4 className="card-title">Grover Theoretical vs. Simulated Chi-Square Validation Sweep</h4>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Qubits (n)</th>
                    <th>Space 2^n</th>
                    <th>Noise p</th>
                    <th>Iterations k*</th>
                    <th>Gates</th>
                    <th>P(Sim)</th>
                    <th>P(Theory Ideal)</th>
                    <th>log2(GAAG)</th>
                    <th>Chi2 p-val</th>
                  </tr>
                </thead>
                <tbody>
                  {data.grover_validation.map((r, i) => (
                    <tr key={i} className={r.noise_p === params.noise_p && r.n_qubits === params.grover_qubits ? 'highlight-row' : ''}>
                      <td>{r.n_qubits}</td>
                      <td>{r.search_space}</td>
                      <td className="mono">{r.noise_p}</td>
                      <td>{r.iterations}</td>
                      <td>{r.gates}</td>
                      <td>{(r.p_sim * 100).toFixed(2)}%</td>
                      <td>{(r.p_theory_ideal * 100).toFixed(2)}%</td>
                      <td className="mono">{r.log2_gaag}</td>
                      <td>{r.chi2_p.toFixed(3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

/* =========================================================================
 * OBJECTIVE 2 VIEW (QUSEC-DYN Actor-Critic RL + QRKEP + QML-IDS vs Classical)
 * ========================================================================= */
export const Objective2View: React.FC<{
  data: Objective2Response | null;
  loading: boolean;
  params: { episodes: number; qml_epochs: number };
  setParams: React.Dispatch<React.SetStateAction<{ episodes: number; qml_epochs: number }>>;
  onRun: () => void;
}> = ({ data, loading, params, setParams, onRun }) => {
  return (
    <div>
      <div className="obj-hero">
        <div>
          <h2>Objective 2: QUSEC-DYN Hybrid Intrusion Detection (Actor-Critic RL + QML-IDS)</h2>
          <p>
            Executes <strong>QRKEP MDI-QKD session setup</strong>, <strong>4-Qubit Quantum Risk Extraction</strong>,
            and <strong>Actor-Critic Reinforcement Learning</strong> alongside <strong>VQC, QCNN, QSVM</strong> and
            classical ML baselines on <span className="mono">QuSecDyn_QOSL_dataset1.csv</span> (4,400 events).
          </p>
        </div>
        <button className="btn btn-ocean" onClick={onRun} disabled={loading}>
          {loading ? <Loader2 size={16} className="spin" /> : <Play size={16} />}
          {loading ? 'Training & Evaluating...' : 'Run Objective 2'}
        </button>
      </div>

      <div className="controls-bar">
        <div className="field">
          <label>RL Training Episodes: {params.episodes}</label>
          <input
            type="range"
            min={15}
            max={50}
            step={5}
            value={params.episodes}
            onChange={(e) => setParams((p) => ({ ...p, episodes: Number(e.target.value) }))}
          />
        </div>
        <div className="field">
          <label>VQC / QCNN Epochs: {params.qml_epochs}</label>
          <input
            type="range"
            min={10}
            max={30}
            step={5}
            value={params.qml_epochs}
            onChange={(e) => setParams((p) => ({ ...p, qml_epochs: Number(e.target.value) }))}
          />
        </div>
      </div>

      {!data ? (
        <div className="card callout-info">
          Click <strong>Run Objective 2</strong> to train the QUSEC-DYN Actor-Critic RL agent, QML-IDS circuits (VQC/QCNN/QSVM), and classical baselines on the QuSecDyn dataset.
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          {/* QRKEP Status + KPI Cards */}
          <div className="grid-4">
            <div className="kpi-card">
              <div className="kpi-label">QRKEP Session Status</div>
              <div className="kpi-value" style={{ fontSize: '1.15rem', display: 'flex', alignItems: 'center', gap: 6 }}>
                <ShieldCheck size={20} color="#0f766e" /> {data.qrkep.session_key_id}
              </div>
              <div className="kpi-sub">
                QBER = {data.qrkep.qber} (&lt;{data.qrkep.qber_threshold}) · {data.qrkep.key_entropy_bits}-bit MDI-QKD
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Actor-Critic Binary Acc</div>
              <div className="kpi-value">{(data.rl_binary_metrics.accuracy * 100).toFixed(2)}%</div>
              <div className="kpi-sub">
                F1 = {data.rl_binary_metrics.f1.toFixed(4)} · Recall = {(data.rl_binary_metrics.recall * 100).toFixed(1)}%
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Multi-Class Accuracy</div>
              <div className="kpi-value">{(data.rl_multiclass_metrics.accuracy * 100).toFixed(2)}%</div>
              <div className="kpi-sub">
                Macro F1 = {data.rl_multiclass_metrics.f1_macro.toFixed(4)} · MCC = {data.rl_multiclass_metrics.mcc.toFixed(3)}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">4-Qubit Risk Feature</div>
              <div className="kpi-value">{data.quantum_risk_summary.mean.toFixed(3)}</div>
              <div className="kpi-sub">
                Mean |ψ₀|² risk · Range [{data.quantum_risk_summary.min.toFixed(2)}, {data.quantum_risk_summary.max.toFixed(2)}]
              </div>
            </div>
          </div>

          {/* Learning Curves */}
          <div className="grid-2">
            <MultiLineChart
              title="QUSEC-DYN Actor-Critic RL Episode Reward Trajectory"
              subtitle={`Policy gradient convergence over ${data.episodes_run} episodes (runtime: ${data.runtime_sec}s)`}
              xLabel="Episode"
              yLabel="Total Episode Reward"
              series={[
                {
                  name: 'Actor-Critic Total Reward',
                  color: '#006994',
                  points: data.rl_history.map((h) => ({ x: h.episode, y: h.total_reward })),
                },
              ]}
            />
            <MultiLineChart
              title="QML-IDS Variational Training Accuracy (VQC vs. QCNN)"
              subtitle="Parameter-shift gradient optimization on 4-PCA ZZFeatureMap quantum state"
              xLabel="Epoch"
              yLabel="Training Accuracy"
              series={[
                {
                  name: 'VQC (4-Qubit)',
                  color: '#00577c',
                  points: data.qml_training_curves.VQC.map((p) => ({ x: p.epoch, y: p.accuracy })),
                },
                {
                  name: 'QCNN (4-Qubit)',
                  color: '#0ea5e9',
                  points: data.qml_training_curves.QCNN.map((p) => ({ x: p.epoch, y: p.accuracy })),
                },
              ]}
            />
          </div>

          {/* Model Comparison & Confusion Matrices */}
          <div className="card">
            <div className="card-header">
              <div>
                <h4 className="card-title">
                  <BarChart3 size={18} color="#006994" /> Detection Benchmark on QuSecDyn_QOSL_dataset1.csv (Hold-Out Evaluation)
                </h4>
                <p className="card-desc">
                  Side-by-side comparison of Legacy Classic IDS, Classical ML, QML-IDS (VQC/QCNN/QSVM), and Proposed QUSEC-DYN Actor-Critic RL.
                </p>
              </div>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Family</th>
                    <th>Accuracy</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1 Score</th>
                    <th>ROC-AUC</th>
                    <th>MCC</th>
                  </tr>
                </thead>
                <tbody>
                  {data.model_comparison.map((r) => (
                    <tr key={r.model} className={r.family.includes('Hybrid') ? 'highlight-row' : ''}>
                      <td style={{ fontWeight: 600 }}>{r.model}</td>
                      <td>
                        <span className="badge badge-ocean">{r.family}</span>
                      </td>
                      <td className="mono">{(r.accuracy * 100).toFixed(2)}%</td>
                      <td className="mono">{r.precision.toFixed(4)}</td>
                      <td className="mono">{r.recall.toFixed(4)}</td>
                      <td className="mono" style={{ fontWeight: 700, color: '#00577c' }}>
                        {r.f1.toFixed(4)}
                      </td>
                      <td className="mono">{r.roc_auc.toFixed(4)}</td>
                      <td className="mono">{r.mcc.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="grid-2">
            <ConfusionMatrixCard
              title="Multi-Class Attack Detection Matrix (Actor-Critic RL)"
              labels={data.rl_multiclass_metrics.labels}
              matrix={data.rl_multiclass_metrics.confusion_matrix}
            />
            <MultiLineChart
              title="NISQ Depolarising Noise Robustness (QML-IDS F1 vs. Noise p)"
              subtitle="Global depolarising attenuation across ZZFeatureMap + variational circuits"
              xLabel="Noise Parameter (p)"
              yLabel="Test F1 Score"
              series={['VQC (4-Qubit)', 'QCNN (4-Qubit)', 'QSVM (Quantum Kernel)'].map((name, idx) => ({
                name,
                color: ['#00577c', '#0284c7', '#38bdf8'][idx],
                points: data.nisq_noise_sweep
                  .filter((d) => d.model === name)
                  .map((d) => ({ x: d.noise_p, y: d.f1 })),
              }))}
            />
          </div>
        </div>
      )}
    </div>
  );
};

/* =========================================================================
 * OBJECTIVE 3 VIEW (QCRI Engine, Monotonicity & Discrimination)
 * ========================================================================= */
export const Objective3View: React.FC<{
  data: Objective3Response | null;
  loading: boolean;
  params: { q_budget: number; backend_fidelity: number };
  setParams: React.Dispatch<React.SetStateAction<{ q_budget: number; backend_fidelity: number }>>;
  onRun: () => void;
}> = ({ data, loading, params, setParams, onRun }) => {
  return (
    <div>
      <div className="obj-hero">
        <div>
          <h2>Objective 3: Quantum Cryptanalytic Risk Index (QCRI) &amp; Threat Scoring</h2>
          <p>
            Quantifies per-asset cryptographic exposure via{' '}
            <span className="mono">QCRI = 0.45·SPTS + 0.35·GAAG_n + 0.20·(1 - F_backend)</span> and validates
            construct validity &amp; discrimination against NIST SP 800-57 on <span className="mono">QuSecDyn_QOSL_dataset1.csv</span>.
          </p>
        </div>
        <button className="btn btn-ocean" onClick={onRun} disabled={loading}>
          {loading ? <Loader2 size={16} className="spin" /> : <Play size={16} />}
          {loading ? 'Computing QCRI...' : 'Run Objective 3'}
        </button>
      </div>

      <div className="controls-bar">
        <div className="field">
          <label>Adversary Logical Qubit Budget</label>
          <select
            value={params.q_budget}
            onChange={(e) => setParams((p) => ({ ...p, q_budget: Number(e.target.value) }))}
          >
            {[2048, 4096, 8192, 12288].map((q) => (
              <option key={q} value={q}>
                {q.toLocaleString()} qubits
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label>Backend Two-Qubit Fidelity: {params.backend_fidelity.toFixed(2)}</label>
          <input
            type="range"
            min={0.85}
            max={0.999}
            step={0.01}
            value={params.backend_fidelity}
            onChange={(e) => setParams((p) => ({ ...p, backend_fidelity: Number(e.target.value) }))}
          />
        </div>
      </div>

      {!data ? (
        <div className="card callout-info">
          Click <strong>Run Objective 3</strong> to compute the QCRI primitive matrix, monotonicity checks, and incremental attack-discrimination AUCs.
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          <div className="grid-4">
            <div className="kpi-card">
              <div className="kpi-label">Monotonicity Theorem</div>
              <div className="kpi-value" style={{ fontSize: '1.15rem', display: 'flex', alignItems: 'center', gap: 6 }}>
                <CheckCircle size={20} color="#0f766e" />
                {data.monotonicity.decreasing_in_symmetric_key && data.monotonicity.non_decreasing_in_qubit_budget
                  ? 'Verified'
                  : 'Check'}
              </div>
              <div className="kpi-sub">Decreasing in AES key size &amp; non-decreasing in Q_budget</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Construct Spearman ρ</div>
              <div className="kpi-value">{data.construct_validity[0]?.spearman_rho_vs_pq_bits.toFixed(3)}</div>
              <div className="kpi-sub">Correlation vs true PQ security bits (negative = stronger risk)</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Weight Stability (250×)</div>
              <div className="kpi-value">{data.weight_sensitivity.median_rank_rho.toFixed(3)}</div>
              <div className="kpi-sub">Median Spearman ρ under Dirichlet weight perturbations</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Flow + QCRI Incremental F1</div>
              <div className="kpi-value">
                {data.incremental_value[data.incremental_value.length - 1]?.f1.toFixed(4)}
              </div>
              <div className="kpi-sub">
                vs Flow Only ({data.incremental_value[0]?.f1.toFixed(4)}) · Runtime {data.runtime_sec}s
              </div>
            </div>
          </div>

          <div className="grid-2">
            <HorizontalBarChart
              title="Cryptographic Target QCRI Risk Ranking (QuSecDyn Dataset)"
              subtitle={`Computed at Q_budget = ${data.q_budget.toLocaleString()}, Fidelity = ${data.backend_fidelity}`}
              items={data.target_breakdown.map((t) => ({
                label: t.target,
                subLabel: `${t.algorithm}-${t.key_bits} (${t.event_count} events)`,
                value: t.qcri,
                highlight: t.qcri >= 0.4,
              }))}
              maxVal={1.0}
            />
            <HorizontalBarChart
              title="Event Discrimination (ROC-AUC) vs Existing Risk Rules"
              subtitle="95% Bootstrap CIs across 4,400 QuSecDyn events"
              items={data.event_discrimination.map((d) => ({
                label: d.measure,
                subLabel: `95% CI [${d.ci_low.toFixed(3)}, ${d.ci_high.toFixed(3)}]`,
                value: d.roc_auc,
                highlight: d.measure.includes('QCRI'),
              }))}
              maxVal={1.0}
            />
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <h4 className="card-title">
                  <Lock size={18} color="#006994" /> RSA QCRI Threat Landscape (Key Size × Adversary Qubits)
                </h4>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Q_budget \ RSA Bits</th>
                      {data.landscape.key_sizes.map((k) => (
                        <th key={k}>{k}-bit</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {data.landscape.rows.map((row) => (
                      <tr key={row.q_budget}>
                        <td className="mono" style={{ fontWeight: 700 }}>
                          {row.q_budget.toLocaleString()}
                        </td>
                        {row.scores.map((val, idx) => (
                          <td
                            key={idx}
                            className="mono"
                            style={{
                              background: `rgba(0, 105, 148, ${0.1 + 0.7 * val})`,
                              color: val > 0.42 ? '#ffffff' : '#1b2a38',
                              fontWeight: 700,
                              textAlign: 'center',
                            }}
                          >
                            {val.toFixed(3)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <h4 className="card-title">Incremental Detection Gain of Adding QCRI Features</h4>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Feature Configuration</th>
                      <th>3-Fold F1</th>
                      <th>ROC-AUC</th>
                      <th>MCC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.incremental_value.map((r) => (
                      <tr key={r.configuration} className={r.configuration.includes('QCRI') ? 'highlight-row' : ''}>
                        <td style={{ fontWeight: 600 }}>{r.configuration}</td>
                        <td className="mono">{r.f1.toFixed(4)}</td>
                        <td className="mono">{r.roc_auc.toFixed(4)}</td>
                        <td className="mono">{r.mcc.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <h4 className="card-title">Standard Cryptographic Primitives Reference Table</h4>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Primitive</th>
                    <th>PQ Sec Bits</th>
                    <th>Logical Qubits Needed</th>
                    <th>SPTS</th>
                    <th>GAAG_n</th>
                    <th>NISQ Penalty</th>
                    <th>QCRI</th>
                    <th>NIST SP 800-57</th>
                  </tr>
                </thead>
                <tbody>
                  {data.primitives.map((p) => (
                    <tr key={p.primitive}>
                      <td style={{ fontWeight: 700 }}>{p.primitive}</td>
                      <td className="mono">{p.pq_security_bits}</td>
                      <td className="mono">{p.q_needed || '—'}</td>
                      <td className="mono">{p.spts.toFixed(4)}</td>
                      <td className="mono">{p.gaag_n.toFixed(4)}</td>
                      <td className="mono">{p.nisq_penalty.toFixed(4)}</td>
                      <td className="mono" style={{ fontWeight: 700, color: '#00577c' }}>
                        {p.qcri.toFixed(4)}
                      </td>
                      <td className="mono">{p.E1_SP800_57.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

/* =========================================================================
 * OBJECTIVE 4 VIEW (QFE-XGB / HQCTC Stacking, Ablation, SHAP & PMRS)
 * ========================================================================= */
export const Objective4View: React.FC<{
  data: Objective4Response | null;
  loading: boolean;
  params: { q_budget: number; backend_fidelity: number };
  setParams: React.Dispatch<React.SetStateAction<{ q_budget: number; backend_fidelity: number }>>;
  onRun: () => void;
}> = ({ data, loading, params, setParams, onRun }) => {
  return (
    <div>
      <div className="obj-hero">
        <div>
          <h2>Objective 4: QFE-XGB / HQCTC Hybrid Ensemble, SHAP XAI &amp; PMRS Migration</h2>
          <p>
            Fuses <span className="mono">[X_flow || X_QCRI || Z_QML]</span> (20 features) into stacked Quantum +
            Residual Booster meta-learner (<span className="mono">α·p_QML + (1-α)·p_GBT</span>), validates via
            McNemar&apos;s test, explains via permutation SHAP, and produces actionable <strong>PMRS</strong> PQC plans.
          </p>
        </div>
        <button className="btn btn-ocean" onClick={onRun} disabled={loading}>
          {loading ? <Loader2 size={16} className="spin" /> : <Play size={16} />}
          {loading ? 'Running QFE-XGB & SHAP...' : 'Run Objective 4'}
        </button>
      </div>

      <div className="controls-bar">
        <div className="field">
          <label>Adversary Logical Qubit Budget</label>
          <select
            value={params.q_budget}
            onChange={(e) => setParams((p) => ({ ...p, q_budget: Number(e.target.value) }))}
          >
            {[2048, 4096, 8192].map((q) => (
              <option key={q} value={q}>
                {q.toLocaleString()} qubits
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label>Backend Fidelity: {params.backend_fidelity.toFixed(2)}</label>
          <input
            type="range"
            min={0.85}
            max={0.999}
            step={0.01}
            value={params.backend_fidelity}
            onChange={(e) => setParams((p) => ({ ...p, backend_fidelity: Number(e.target.value) }))}
          />
        </div>
      </div>

      {!data ? (
        <div className="card callout-info">
          Click <strong>Run Objective 4</strong> to execute QFE-XGB / HQCTC hybrid stacking, ablation comparison, McNemar validation, SHAP attribution, and PMRS migration scoring.
        </div>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          <div className="grid-4">
            <div className="kpi-card">
              <div className="kpi-label">QFE-XGB Holdout F1</div>
              <div className="kpi-value">{data.holdout_metrics.f1.toFixed(4)}</div>
              <div className="kpi-sub">
                Acc {(data.holdout_metrics.accuracy * 100).toFixed(2)}% · ROC-AUC {data.holdout_metrics.roc_auc.toFixed(4)}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Meta-Learner Weight α</div>
              <div className="kpi-value">{data.learned_alpha.toFixed(2)}</div>
              <div className="kpi-sub">
                {(data.learned_alpha * 100).toFixed(0)}% Quantum VQC + {((1 - data.learned_alpha) * 100).toFixed(0)}% GBT Residual
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">McNemar vs Random Forest</div>
              <div className="kpi-value">χ² = {data.mcnemar_test.chi2}</div>
              <div className="kpi-sub">
                Proposed+{data.mcnemar_test.proposed_only_correct} / RF+{data.mcnemar_test.baseline_only_correct} (p={data.mcnemar_test.p_value.toExponential(2)})
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Holdout Mean PMRS</div>
              <div className="kpi-value">{data.pmrs_summary.mean_pmrs.toFixed(1)} / 100</div>
              <div className="kpi-sub">
                Critical events: {data.pmrs_summary.band_counts.Critical ?? 0} · Runtime {data.runtime_sec}s
              </div>
            </div>
          </div>

          <div className="grid-2">
            <MultiLineChart
              title="Stacked Meta-Learner Blending Curve (F1 vs. Quantum Weight α)"
              subtitle="Out-of-fold 3-fold optimization over α ∈ [0, 1] balancing VQC and Residual Booster"
              xLabel="Quantum Stacking Weight (α)"
              yLabel="Validation F1"
              series={[
                {
                  name: 'Stacked Ensemble F1',
                  color: '#006994',
                  points: data.alpha_curve.map((c) => ({ x: c.alpha, y: c.f1 })),
                },
              ]}
            />
            <HorizontalBarChart
              title="Dual SHAP Top Feature Attribution (Absolute Probability Impact)"
              subtitle={`Family Share — ${data.family_shares.map((f) => `${f.family}: ${f.share_pct}%`).join(' | ')}`}
              items={data.shap_importance.slice(0, 10).map((f) => ({
                label: f.feature,
                subLabel: f.family,
                value: f.importance,
                highlight: f.family !== 'Flow Telemetry',
              }))}
            />
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <h4 className="card-title">Ablation Study &amp; Classical IDS Comparison (3-Fold CV)</h4>
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Configuration / Model</th>
                      <th>Family</th>
                      <th>Accuracy</th>
                      <th>F1</th>
                      <th>ROC-AUC</th>
                      <th>MCC</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.ablation_comparison.map((r) => (
                      <tr key={r.model} className={r.family === 'Proposed' ? 'highlight-row' : ''}>
                        <td style={{ fontWeight: 600 }}>{r.model}</td>
                        <td>
                          <span className="badge badge-ocean">{r.family}</span>
                        </td>
                        <td className="mono">{(r.accuracy * 100).toFixed(2)}%</td>
                        <td className="mono" style={{ fontWeight: 700, color: '#00577c' }}>
                          {r.f1.toFixed(4)}
                        </td>
                        <td className="mono">{r.roc_auc.toFixed(4)}</td>
                        <td className="mono">{r.mcc.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <ConfusionMatrixCard
              title="Hold-Out Binary Confusion Matrix (Full QFE-XGB)"
              labels={['No_Attack', 'Quantum_Attack']}
              matrix={[
                [data.holdout_confusion_matrix.tn, data.holdout_confusion_matrix.fp],
                [data.holdout_confusion_matrix.fn, data.holdout_confusion_matrix.tp],
              ]}
            />
          </div>

          <div className="card">
            <div className="card-header">
              <div>
                <h4 className="card-title">
                  <AlertTriangle size={18} color="#006994" /> PMRS Asset Prioritisation &amp; NIST PQC Migration Plan (QuSecDyn Targets)
                </h4>
                <p className="card-desc">
                  Hold-out risk scoring mapping every QuSecDyn target asset to its optimal NIST FIPS 203/204/205 migration path.
                </p>
              </div>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Target Asset</th>
                    <th>Current Crypto</th>
                    <th>Holdout Events</th>
                    <th>Attack Rate</th>
                    <th>Mean QCRI</th>
                    <th>Mean PMRS</th>
                    <th>Risk Band</th>
                    <th>Recommended NIST PQC Migration</th>
                  </tr>
                </thead>
                <tbody>
                  {data.asset_migration_plan.map((a) => (
                    <tr key={a.target}>
                      <td style={{ fontWeight: 700 }}>{a.target}</td>
                      <td className="mono">{a.algorithm}</td>
                      <td>{a.events}</td>
                      <td className="mono">{a.observed_attack_pct.toFixed(1)}%</td>
                      <td className="mono">{a.mean_qcri.toFixed(4)}</td>
                      <td className="mono" style={{ fontWeight: 700 }}>
                        {a.mean_pmrs.toFixed(1)}
                      </td>
                      <td>
                        <span
                          className={`badge ${
                            a.risk_band === 'Critical'
                              ? 'badge-crit'
                              : a.risk_band === 'High'
                                ? 'badge-warn'
                                : 'badge-ok'
                          }`}
                        >
                          {a.risk_band}
                        </span>
                      </td>
                      <td style={{ fontSize: '0.82rem' }}>{a.recommended_pqc}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
