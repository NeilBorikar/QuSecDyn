import React, { useState } from 'react';
import { ArrowRight, CheckCircle2, Cpu, Layers, Lock, ShieldAlert, Sparkles } from 'lucide-react';

interface NodeDetail {
  id: string;
  title: string;
  tag: string;
  summary: string;
  inputs: string;
  outputs: string;
}

const ARCH_DETAILS: Record<string, NodeDetail> = {
  qrkep: {
    id: 'qrkep',
    title: 'QRKEP — Quantum-Resilient Key Exchange Protocol',
    tag: 'Figure 1 · Left Subsystem',
    summary:
      'Establishes tamper-evident keys using Measurement-Device-Independent QKD (MDI-QKD) and executes adaptive session encryption/decryption with continuous key refresh triggered by ASOE.',
    inputs: 'Quantum-encoded network traffic & plaintext session payloads',
    outputs: 'Session key ID, QBER telemetry (~0.01), and encrypted transmission channel',
  },
  qtrl: {
    id: 'qtrl',
    title: 'QTRL — Quantum Threat Representation Learning',
    tag: 'Figure 1 · Monitoring Pillar 1',
    summary:
      'Transforms raw flow & circuit metrics (qubit_count, gate_depth, noise_level, grover_iterations, shor_cycle_count) into entangled 4-qubit Ry+CNOT quantum risk features.',
    inputs: 'Normalized 11 QuSecDyn flow features (X_scaled)',
    outputs: 'Quantum risk scalar |psi_0|^2 & ZZFeatureMap Z_QML latent vector',
  },
  qri: {
    id: 'qri',
    title: 'QRI — Quantum Relationship Intelligence',
    tag: 'Figure 1 · Monitoring Pillar 2',
    summary:
      'Correlates attacker quantum capability against the target cryptographic primitive (RSA, AES, AIMODEL) using Shor Periodicity Threat Score (SPTS) and Grover Gain (GAAG_n).',
    inputs: 'Cryptographic algorithm, key_bits, Q_budget, backend fidelity',
    outputs: 'QCRI = 0.45·SPTS + 0.35·GAAG_n + 0.20·(1 - F_backend)',
  },
  aqte: {
    id: 'aqte',
    title: 'AQTE — Adaptive Quantum Threat Evolution',
    tag: 'Figure 1 · Monitoring Pillar 3',
    summary:
      'Tracks evolving NISQ noise levels, adversarial confidence shifts (model_confidence_before vs after), and zero-day hybrid attack trajectories over time.',
    inputs: 'Sequential telemetry window & NISQ noise sweeps',
    outputs: 'Drift & adversarial vulnerability indicators',
  },
  aqdi: {
    id: 'aqdi',
    title: 'AQDI — Autonomous Quantum Defense Intelligence',
    tag: 'Figure 1 · Core Decision Engine',
    summary:
      'Actor-Critic Reinforcement Learning agent + QFE-XGB hybrid meta-ensemble that classifies benign vs Shor/Grover/Quantum_Adversarial attacks and selects the optimal mitigation action (Actions 0–3).',
    inputs: 'Fused representation [X_flow || X_QCRI || Z_QML] & Quantum Risk',
    outputs: 'Attack probability, multi-class label, and defense action',
  },
  asoe: {
    id: 'asoe',
    title: 'ASOE — Adaptive Security Optimization Engine',
    tag: 'Figure 1 · Closed-Loop Feedback',
    summary:
      'Converts AQDI threat detections & PMRS scores into concrete actions: QRKEP key rotation, node isolation, or NIST PQC algorithm migration (ML-KEM / ML-DSA / AES-256).',
    inputs: 'Optimal defense action & PMRS risk band',
    outputs: 'Feedback signal to QRKEP Adaptive Resilience Cycle',
  },
  stage1: {
    id: 'stage1',
    title: 'Stage 1: Data Acquisition (QuSecDyn_QOSL_dataset1.csv)',
    tag: 'Figure 2.1 · Pipeline Input',
    summary:
      'Ingests 4,400 labeled quantum & adversarial security telemetry events spanning Shor (1,100), Grover (1,980), and Quantum_Adversarial (1,320) vectors across 11 target systems.',
    inputs: '11 flow telemetry columns + target crypto labels + QML/Classic IDS labels',
    outputs: 'Clean standardized feature matrix X_flow & parsed (algorithm, key_bits)',
  },
  stage2: {
    id: 'stage2',
    title: 'Stage 2: Quantum Circuit Simulation (Objective 1 & Paper 2)',
    tag: 'Figure 2.1 · Circuit Engine',
    summary:
      'Simulates exact Shor order-finding (QPE + Inverse QFT) and Grover amplitude amplification (Oracle + Diffusion) under configurable depolarising noise to quantify circuit difficulty.',
    inputs: 'n qubits (Grover), modulus N (Shor), depolarising noise p',
    outputs: 'Circuit depth, gate counts, P(success), chi-square validation & GAAG',
  },
  stage3: {
    id: 'stage3',
    title: 'Stage 3: QCRI Feature Engineering (Objective 3)',
    tag: 'Figure 2.1 · Risk Quantification',
    summary:
      'Computes SPTS, normalized Grover gain GAAG_n, NISQ fidelity penalty, qubit budget ratio R_q, and composite QCRI [0,1] per event and target.',
    inputs: 'Stage 2 circuit outputs + target cryptographic parameters',
    outputs: '5 QCRI cryptanalytic risk features (X_QCRI)',
  },
  stage4: {
    id: 'stage4',
    title: 'Stage 4: Hybrid Feature Fusion (X_hybrid)',
    tag: 'Figure 2.1 · Multimodal Fusion',
    summary:
      'Concatenates classical telemetry X_flow (11 dims), cryptanalytic posture X_QCRI (5 dims), and frozen 4-qubit ZZFeatureMap+RealAmplitudes expectation values Z_QML (4 dims).',
    inputs: 'X_flow || X_QCRI || Z_QML',
    outputs: '20-dimensional fused quantum-classical tensor X_hybrid',
  },
  stage5: {
    id: 'stage5',
    title: 'Stage 5: QFE-XGB & Actor-Critic Hybrid Ensemble (Objective 4)',
    tag: 'Figure 2.1 · Stacked Meta-Learner',
    summary:
      'Combines Quantum Base Classifier (VQC / QCNN / QSVM) with Gradient-Boosted residual tree model on X_hybrid via cross-validated alpha stacking: p = alpha·p_QML + (1-alpha)·p_GBT.',
    inputs: '20-dim X_hybrid + out-of-fold probability tuning',
    outputs: 'Calibrated threat probability, Actor-Critic policy & ablation benchmarks',
  },
  stage6: {
    id: 'stage6',
    title: 'Stage 6: Evaluation, Dual SHAP XAI & PMRS (Objective 4)',
    tag: 'Figure 2.1 · Governance & Migration',
    summary:
      'Audits statistical significance (McNemar & Wilcoxon), extracts permutation SHAP attribution across Flow/QCRI/Z_QML families, and maps risk into PMRS (0–100) + NIST PQC migration plans.',
    inputs: 'Hold-out predictions, feature perturbations, asset crypto metadata',
    outputs: 'SHAP rankings, PMRS bands (Low/Moderate/High/Critical), FIPS 203/204 plan',
  },
};

export const ArchitectureView: React.FC<{ onJumpTab: (tab: string) => void }> = ({ onJumpTab }) => {
  const [selected, setSelected] = useState<string>('aqdi');
  const detail = ARCH_DETAILS[selected];

  const objectives = [
    {
      num: 'Objective 1',
      tab: 'obj1',
      icon: <Cpu size={18} />,
      title: 'Assess Resilience via Quantum Circuit Simulation',
      desc: 'Paper 2 core: Mathematical modelling & exact state-vector simulation of Shor & Grover circuits under NISQ noise.',
    },
    {
      num: 'Objective 2',
      tab: 'obj2',
      icon: <ShieldAlert size={18} />,
      title: 'Hybrid Framework for Quantum Attack Detection (QUSEC-DYN)',
      desc: 'QRKEP MDI-QKD setup + 4-Qubit Quantum Risk Extractor + Actor-Critic RL & VQC/QCNN/QSVM intrusion detection.',
    },
    {
      num: 'Objective 3',
      tab: 'obj3',
      icon: <Lock size={18} />,
      title: 'Propose Quantum-Safe Cryptographic Risk Metric (QCRI)',
      desc: 'Composite QCRI integrating Shor SPTS, Grover GAAG_n, & NISQ penalty; validated against NIST SP 800-57.',
    },
    {
      num: 'Objective 4',
      tab: 'obj4',
      icon: <Sparkles size={18} />,
      title: 'Validate Efficiency via QFE-XGB Ensemble, SHAP & PMRS',
      desc: 'Hybrid [X_flow || X_QCRI || Z_QML] stacking, McNemar validation, SHAP attribution & NIST PQC migration.',
    },
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {/* Study Objectives Roadmap */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">
              <Layers size={20} color="#006994" /> Study Objectives &amp; End-to-End Research Workflow
            </h3>
            <p className="card-desc">
              Unified implementation linking Conference Paper 2 (Grover/Shor Simulation), Objective 2 (QUSEC-DYN RL + QML-IDS),
              and Objectives 3–4 (QCRI + QFE-XGB + PMRS) on <span className="mono">QuSecDyn_QOSL_dataset1.csv</span>.
            </p>
          </div>
        </div>
        <div className="grid-4">
          {objectives.map((o) => (
            <div
              key={o.num}
              onClick={() => onJumpTab(o.tab)}
              style={{
                background: 'linear-gradient(180deg, #f0f9ff 0%, #ffffff 100%)',
                border: '1px solid #bae6fd',
                borderRadius: 12,
                padding: '14px 15px',
                cursor: 'pointer',
                display: 'flex',
                flexDirection: 'column',
                justifyContent: 'space-between',
                gap: 8,
              }}
            >
              <div>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', color: '#006994', fontWeight: 700, fontSize: '0.82rem' }}>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                    {o.icon} {o.num}
                  </span>
                  <ArrowRight size={15} />
                </div>
                <h4 style={{ margin: '8px 0 4px', fontSize: '0.94rem', color: '#064463' }}>{o.title}</h4>
                <p style={{ margin: 0, fontSize: '0.81rem', color: '#43576b' }}>{o.desc}</p>
              </div>
              <span style={{ fontSize: '0.76rem', fontWeight: 700, color: '#0284c7' }}>Open Simulation →</span>
            </div>
          ))}
        </div>
      </div>

      {/* Interactive Inspector Banner */}
      <div className="callout-info" style={{ display: 'flex', flexWrap: 'wrap', gap: 16, alignItems: 'center', justifyContent: 'space-between' }}>
        <div>
          <span className="badge badge-ocean" style={{ marginBottom: 6 }}>
            <CheckCircle2 size={13} /> Click any module below to inspect how the model works
          </span>
          <h4 style={{ margin: '4px 0', color: '#064463', fontSize: '1rem' }}>{detail.title}</h4>
          <p style={{ margin: '0 0 6px', fontSize: '0.86rem', color: '#334155' }}>{detail.summary}</p>
          <div style={{ display: 'flex', gap: 18, flexWrap: 'wrap', fontSize: '0.8rem' }}>
            <span>
              <strong>Inputs:</strong> {detail.inputs}
            </span>
            <span>
              <strong>Outputs:</strong> {detail.outputs}
            </span>
          </div>
        </div>
        <span className="badge badge-ocean">{detail.tag}</span>
      </div>

      {/* Figure 1: QUSEC-DYN System Architecture */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">Figure 1: Proposed QUSEC-DYN Framework Architecture (Objective 2)</h3>
            <p className="card-desc">
              Couples Quantum-Resilient Key Exchange (QRKEP) with Autonomous Quantum Defense Intelligence (AQDI) and closed-loop ASOE feedback.
            </p>
          </div>
        </div>
        <svg viewBox="0 0 960 360" style={{ width: '100%', height: 'auto', display: 'block' }}>
          <defs>
            <marker id="arrowBlue" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
              <path d="M0,0 L8,4 L0,8 z" fill="#006994" />
            </marker>
          </defs>

          {/* Left Container: QRKEP */}
          <rect
            x="20"
            y="24"
            width="360"
            height="306"
            rx="16"
            fill="#f0f9ff"
            stroke={selected === 'qrkep' ? '#00577c' : '#7dd3fc'}
            strokeWidth={selected === 'qrkep' ? 3 : 1.6}
            className="arch-node"
            onClick={() => setSelected('qrkep')}
          />
          <text x="200" y="50" textAnchor="middle" fontSize="13.5" fontWeight="800" fill="#064463">
            Quantum-Resilient Key Exchange Protocol (QRKEP)
          </text>

          {[
            { y: 68, text: '1. Measurement Device Independent QKD (MDI-QKD)', fill: '#fef9c3', stroke: '#ca8a04' },
            { y: 110, text: '2. Adaptive Secure Session Key Establishment', fill: '#ffedd5', stroke: '#ea580c' },
            { y: 152, text: '3. Adaptive Session Encryption', fill: '#dcfce7', stroke: '#16a34a' },
            { y: 194, text: '4. Secure Data Transmission', fill: '#e0e7ff', stroke: '#4f46e5' },
            { y: 236, text: '5. Adaptive Session Decryption', fill: '#e0f2fe', stroke: '#0284c7' },
            { y: 278, text: '6. Adaptive Resilience Cycle (Key Refresh)', fill: '#fce7f3', stroke: '#db2777' },
          ].map((b, i) => (
            <g key={b.text} className="arch-node" onClick={() => setSelected('qrkep')}>
              <rect x="48" y={b.y} width="304" height="32" rx="8" fill={b.fill} stroke={b.stroke} strokeWidth="1.2" />
              <text x="200" y={b.y + 20} textAnchor="middle" fontSize="11.5" fontWeight="700" fill="#1b2a38">
                {b.text}
              </text>
              {i < 5 && (
                <line x1="200" y1={b.y + 32} x2="200" y2={b.y + 42} stroke="#006994" strokeWidth="1.6" markerEnd="url(#arrowBlue)" />
              )}
            </g>
          ))}

          {/* Right Container: Quantum Threat Detection */}
          <rect
            x="450"
            y="24"
            width="490"
            height="270"
            rx="16"
            fill="#faf6ee"
            stroke="#d6c7b2"
            strokeWidth="1.6"
          />
          <text x="695" y="50" textAnchor="middle" fontSize="13.5" fontWeight="800" fill="#064463">
            Quantum Threat Detection &amp; Monitoring Framework
          </text>

          {/* Top 3 Pillars */}
          {[
            { id: 'qtrl', x: 470, label: 'QTRL', sub: 'Quantum Threat\nRepresentation', fill: '#fee2e2', stroke: '#dc2626' },
            { id: 'qri', x: 625, label: 'QRI', sub: 'Quantum Relationship\nIntelligence', fill: '#fef9c3', stroke: '#ca8a04' },
            { id: 'aqte', x: 780, label: 'AQTE', sub: 'Adaptive Quantum\nThreat Evolution', fill: '#d1fae5', stroke: '#059669' },
          ].map((p) => (
            <g key={p.id} className="arch-node" onClick={() => setSelected(p.id)}>
              <rect
                x={p.x}
                y="68"
                width="140"
                height="62"
                rx="10"
                fill={p.fill}
                stroke={selected === p.id ? '#00577c' : p.stroke}
                strokeWidth={selected === p.id ? 3 : 1.4}
              />
              <text x={p.x + 70} y="89" textAnchor="middle" fontSize="12.5" fontWeight="800" fill="#1b2a38">
                {p.label}
              </text>
              <text x={p.x + 70} y="106" textAnchor="middle" fontSize="10" fontWeight="600" fill="#334155">
                {p.sub.split('\n')[0]}
              </text>
              <text x={p.x + 70} y="119" textAnchor="middle" fontSize="10" fontWeight="600" fill="#334155">
                {p.sub.split('\n')[1]}
              </text>
              <line x1={p.x + 70} y1="130" x2={p.x + 70} y2="155" stroke="#006994" strokeWidth="1.6" markerEnd="url(#arrowBlue)" />
            </g>
          ))}

          {/* AQDI Box */}
          <g className="arch-node" onClick={() => setSelected('aqdi')}>
            <rect
              x="515"
              y="157"
              width="360"
              height="48"
              rx="10"
              fill="#e0f2fe"
              stroke={selected === 'aqdi' ? '#00577c' : '#0284c7'}
              strokeWidth={selected === 'aqdi' ? 3 : 1.8}
            />
            <text x="695" y="178" textAnchor="middle" fontSize="12.5" fontWeight="800" fill="#064463">
              Autonomous Quantum Defense Intelligence (AQDI)
            </text>
            <text x="695" y="194" textAnchor="middle" fontSize="10.5" fill="#00577c" fontWeight="600">
              Actor-Critic RL Policy + QML Feature Extractor + QFE-XGB
            </text>
          </g>

          <line x1="695" y1="205" x2="695" y2="230" stroke="#006994" strokeWidth="1.8" markerEnd="url(#arrowBlue)" />

          {/* ASOE Box */}
          <g className="arch-node" onClick={() => setSelected('asoe')}>
            <rect
              x="515"
              y="232"
              width="360"
              height="44"
              rx="10"
              fill="#dcfce7"
              stroke={selected === 'asoe' ? '#00577c' : '#16a34a'}
              strokeWidth={selected === 'asoe' ? 3 : 1.6}
            />
            <text x="695" y="252" textAnchor="middle" fontSize="12.5" fontWeight="800" fill="#064463">
              Adaptive Security Optimization Engine (ASOE)
            </text>
            <text x="695" y="267" textAnchor="middle" fontSize="10" fill="#166534" fontWeight="600">
              Key Rotation · Threat Containment · NIST PQC Selection
            </text>
          </g>

          {/* Inter-module arrows */}
          <line
            x1="352"
            y1="210"
            x2="512"
            y2="182"
            stroke="#0284c7"
            strokeWidth="2"
            strokeDasharray="6 4"
            markerEnd="url(#arrowBlue)"
          />
          <text x="415" y="185" textAnchor="middle" fontSize="10" fontWeight="700" fill="#0284c7">
            Telemetry Flow
          </text>

          <path
            d="M 695 276 L 695 342 L 200 342 L 200 314"
            fill="none"
            stroke="#006994"
            strokeWidth="2"
            markerEnd="url(#arrowBlue)"
          />
          <text x="448" y="336" textAnchor="middle" fontSize="10.5" fontWeight="700" fill="#006994">
            Closed-Loop Feedback: Trigger Key Refresh &amp; Adaptive Optimization
          </text>
        </svg>
      </div>

      {/* Figure 2.1: QFE-XGB 6-Stage Pipeline */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">Figure 2.1: 6-Stage QFE-XGB / HQCTC Pipeline (Objectives 1, 3 &amp; 4)</h3>
            <p className="card-desc">
              Click any stage to view mathematical formulations, feature tensors, and validation outputs.
            </p>
          </div>
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(195px, 1fr))', gap: 12 }}>
          {[
            { id: 'stage1', num: 'Stage 1', name: 'Data Acquisition', sub: 'QuSecDyn_QOSL (4,400 events)' },
            { id: 'stage2', num: 'Stage 2', name: 'Quantum Simulation', sub: 'Shor & Grover Circuits (Obj 1)' },
            { id: 'stage3', num: 'Stage 3', name: 'QCRI Engineering', sub: 'SPTS, GAAG, NISQ, R_q (Obj 3)' },
            { id: 'stage4', num: 'Stage 4', name: 'Hybrid Fusion', sub: 'X_flow || X_QCRI || Z_QML' },
            { id: 'stage5', num: 'Stage 5', name: 'QFE-XGB Ensemble', sub: 'QML + Booster Meta-Learner' },
            { id: 'stage6', num: 'Stage 6', name: 'Evaluation & XAI', sub: 'SHAP, McNemar & PMRS (Obj 4)' },
          ].map((s) => {
            const active = selected === s.id;
            return (
              <button
                key={s.id}
                type="button"
                onClick={() => setSelected(s.id)}
                style={{
                  textAlign: 'left',
                  padding: '13px 14px',
                  borderRadius: 12,
                  cursor: 'pointer',
                  border: active ? '2px solid #00577c' : '1px solid #bae6fd',
                  background: active ? '#e0f2fe' : '#ffffff',
                  transition: 'all 0.15s ease',
                }}
              >
                <div style={{ fontSize: '0.74rem', fontWeight: 800, color: '#0284c7', textTransform: 'uppercase' }}>
                  {s.num}
                </div>
                <div style={{ fontSize: '0.94rem', fontWeight: 700, color: '#064463', margin: '4px 0 3px' }}>
                  {s.name}
                </div>
                <div style={{ fontSize: '0.79rem', color: '#43576b' }}>{s.sub}</div>
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
};
