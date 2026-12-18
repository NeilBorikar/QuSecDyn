import React, { useState } from 'react';
import { GitCompare, Loader2, Play, BarChart3, Layers, Database } from 'lucide-react';
import type { CrossDatasetComparisonResponse, DatasetMeta } from '../types/simulation';

type MetricKey = 'f1' | 'accuracy' | 'roc_auc' | 'mcc';

const DATASET_COLORS = ['#00577c', '#0284c7', '#0f766e', '#d97706', '#6366f1'];

export const CrossDatasetView: React.FC<{
  datasets: DatasetMeta[];
  data: CrossDatasetComparisonResponse | null;
  loading: boolean;
  onRunCompare: (selectedIds: string[]) => void;
  onSelectDataset: (id: string) => void;
}> = ({ datasets, data, loading, onRunCompare, onSelectDataset }) => {
  const [selectedIds, setSelectedIds] = useState<string[]>(datasets.map((d) => d.id));
  const [metric, setMetric] = useState<MetricKey>('f1');

  // Keep newly uploaded datasets automatically checked
  React.useEffect(() => {
    setSelectedIds((prev) => {
      const merged = new Set([...prev, ...datasets.map((d) => d.id)]);
      return Array.from(merged).filter((id) => datasets.some((d) => d.id === id));
    });
  }, [datasets]);

  const toggleId = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id)
        ? prev.length > 1
          ? prev.filter((x) => x !== id)
          : prev
        : [...prev, id]
    );
  };

  // Group model reactions by model name for side-by-side comparison
  const uniqueModels = data
    ? Array.from(new Set(data.model_reaction.map((r) => r.model)))
    : [];
  const datasetOrder = data ? data.objective_summary.map((o) => ({ id: o.dataset_id, name: o.dataset_name })) : [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="obj-hero">
        <div>
          <h2>Cross-Dataset Reaction: How All Objectives &amp; Models React Across Datasets</h2>
          <p>
            Select any combination of built-in datasets and your uploaded CSVs to benchmark how{' '}
            <strong>Objectives 1–4</strong>, <strong>Actor-Critic RL</strong>, <strong>QML-IDS (VQC/QCNN/QSVM)</strong>,
            <strong> Classical ML</strong>, and <strong>QFE-XGB</strong> adapt across differing attack distributions and NISQ noise regimes.
          </p>
        </div>
        <button
          className="btn btn-ocean"
          onClick={() => onRunCompare(selectedIds)}
          disabled={loading || selectedIds.length === 0}
        >
          {loading ? <Loader2 size={16} className="spin" /> : <Play size={16} />}
          {loading ? 'Benchmarking Datasets...' : `Run Comparison (${selectedIds.length} Datasets)`}
        </button>
      </div>

      {/* Dataset Selector Checklist */}
      <div className="card">
        <div className="card-header">
          <div>
            <h4 className="card-title">
              <Database size={18} color="#006994" /> Datasets Included in Cross-Dataset Benchmark
            </h4>
            <p className="card-desc">Check datasets to compare side-by-side (upload more CSVs using the top Dataset Bar).</p>
          </div>
          <div className="field" style={{ minWidth: 180 }}>
            <label>Comparison Metric</label>
            <select value={metric} onChange={(e) => setMetric(e.target.value as MetricKey)}>
              <option value="f1">F1 Score</option>
              <option value="accuracy">Accuracy</option>
              <option value="roc_auc">ROC-AUC</option>
              <option value="mcc">MCC (Matthews)</option>
            </select>
          </div>
        </div>
        <div className="grid-3">
          {datasets.map((ds) => {
            const checked = selectedIds.includes(ds.id);
            return (
              <label
                key={ds.id}
                style={{
                  display: 'flex',
                  alignItems: 'flex-start',
                  gap: 10,
                  padding: '12px 14px',
                  borderRadius: 12,
                  cursor: 'pointer',
                  border: checked ? '2px solid #006994' : '1px solid #dfd5c3',
                  background: checked ? '#f0f9ff' : '#ffffff',
                }}
              >
                <input
                  type="checkbox"
                  checked={checked}
                  onChange={() => toggleId(ds.id)}
                  style={{ marginTop: 3, accentColor: '#006994' }}
                />
                <div style={{ flex: 1 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, alignItems: 'center' }}>
                    <strong style={{ fontSize: '0.9rem', color: '#064463' }}>{ds.name}</strong>
                    <span className="badge badge-ocean">{ds.source}</span>
                  </div>
                  <div style={{ fontSize: '0.79rem', color: '#43576b', marginTop: 3 }}>{ds.description}</div>
                  <div className="mono" style={{ fontSize: '0.75rem', color: '#006994', marginTop: 6 }}>
                    {ds.total_events.toLocaleString()} rows · {ds.attack_rate_pct}% attack · noise {ds.mean_noise}
                  </div>
                </div>
              </label>
            );
          })}
        </div>
      </div>

      {!data ? (
        <div className="card callout-info">
          Click <strong>Run Comparison</strong> above to run Objectives 1–4 across the selected datasets and inspect how every model reacts.
        </div>
      ) : (
        <>
          {/* Dataset Telemetry Profiles */}
          <div className="card">
            <div className="card-header">
              <h4 className="card-title">
                <Layers size={18} color="#006994" /> Dataset Telemetry &amp; Circuit Profiles
              </h4>
              <span className="badge badge-ocean">Runtime: {data.runtime_sec}s</span>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Dataset</th>
                    <th>Events</th>
                    <th>Attack Share</th>
                    <th>Mean Noise</th>
                    <th>Mean Qubits</th>
                    <th>Mean Gate Depth</th>
                    <th>Unique Targets</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {data.dataset_profiles.map((p) => (
                    <tr key={p.dataset_id}>
                      <td style={{ fontWeight: 700 }}>{p.dataset_name}</td>
                      <td className="mono">{p.rows.toLocaleString()}</td>
                      <td className="mono">{p.attack_rate_pct}%</td>
                      <td className="mono">{p.mean_noise.toFixed(4)}</td>
                      <td className="mono">{p.mean_qubits}</td>
                      <td className="mono">{p.mean_gate_depth}</td>
                      <td className="mono">{p.targets_count}</td>
                      <td>
                        <button className="btn btn-outline" style={{ padding: '4px 10px', fontSize: '0.76rem' }} onClick={() => onSelectDataset(p.dataset_id)}>
                          Inspect Dataset
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* All-Objective Reaction Matrix */}
          <div className="card">
            <div className="card-header">
              <div>
                <h4 className="card-title">
                  <GitCompare size={18} color="#006994" /> Objectives 1–4 Reaction Summary Across Datasets
                </h4>
                <p className="card-desc">
                  Shows how Grover resilience (Obj 1), Actor-Critic RL (Obj 2), QCRI gain (Obj 3), and QFE-XGB + SHAP + PMRS (Obj 4) shift per dataset.
                </p>
              </div>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Dataset</th>
                    <th>Obj 1 · Grover P</th>
                    <th>Obj 2 · RL Acc</th>
                    <th>Obj 2 · RL F1</th>
                    <th>Obj 3 · QCRI AUC</th>
                    <th>Obj 3 · ΔF1 (+QCRI)</th>
                    <th>Obj 4 · QFE-XGB F1</th>
                    <th>Obj 4 · α (QML Wt)</th>
                    <th>Obj 4 · Mean PMRS</th>
                    <th>Top SHAP Driver</th>
                  </tr>
                </thead>
                <tbody>
                  {data.objective_summary.map((row) => (
                    <tr key={row.dataset_id}>
                      <td style={{ fontWeight: 700, color: '#064463' }}>{row.dataset_name}</td>
                      <td className="mono">{(row.obj1_grover_p * 100).toFixed(2)}%</td>
                      <td className="mono">{(row.obj2_rl_acc * 100).toFixed(2)}%</td>
                      <td className="mono" style={{ fontWeight: 700, color: '#00577c' }}>{row.obj2_rl_f1.toFixed(4)}</td>
                      <td className="mono">{row.obj3_qcri_auc.toFixed(4)}</td>
                      <td className="mono">{row.obj3_delta_f1_pp >= 0 ? `+${row.obj3_delta_f1_pp}` : row.obj3_delta_f1_pp} pp</td>
                      <td className="mono" style={{ fontWeight: 700, color: '#0f766e' }}>{row.obj4_qfexgb_f1.toFixed(4)}</td>
                      <td className="mono">{row.obj4_alpha.toFixed(2)}</td>
                      <td className="mono">{row.obj4_mean_pmrs.toFixed(1)}</td>
                      <td className="mono" style={{ fontSize: '0.78rem' }}>{row.top_shap_feature}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Model-by-Model Multi-Dataset Visual Chart */}
          <div className="card">
            <div className="card-header">
              <div>
                <h4 className="card-title">
                  <BarChart3 size={18} color="#006994" /> Model Reaction Chart — {metric.toUpperCase()} Across Datasets
                </h4>
                <p className="card-desc">
                  Each bar shows how a given Quantum, RL, or Classical model responds across the selected datasets.
                </p>
              </div>
              <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
                {datasetOrder.map((d, idx) => (
                  <span key={d.id} style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: '0.8rem', fontWeight: 600 }}>
                    <span style={{ width: 11, height: 11, borderRadius: 3, background: DATASET_COLORS[idx % DATASET_COLORS.length] }} />
                    {d.name}
                  </span>
                ))}
              </div>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              {uniqueModels.map((modelName) => {
                const rows = data.model_reaction.filter((r) => r.model === modelName);
                const family = rows[0]?.family ?? '';
                return (
                  <div key={modelName} style={{ paddingBottom: 10, borderBottom: '1px solid #f0e8da' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                      <strong style={{ fontSize: '0.88rem', color: '#064463' }}>{modelName}</strong>
                      <span className="badge badge-ocean">{family}</span>
                    </div>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
                      {datasetOrder.map((d, idx) => {
                        const match = rows.find((r) => r.dataset_id === d.id);
                        if (!match) return null;
                        const val = match[metric];
                        const pct = Math.min(100, Math.max(0, val * 100));
                        const color = DATASET_COLORS[idx % DATASET_COLORS.length];
                        return (
                          <div key={d.id} style={{ display: 'grid', gridTemplateColumns: '200px 1fr 70px', gap: 10, alignItems: 'center' }}>
                            <span style={{ fontSize: '0.78rem', color: '#43576b', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                              {d.name}
                            </span>
                            <div style={{ height: 10, borderRadius: 999, background: '#efe7d8', overflow: 'hidden' }}>
                              <div style={{ width: `${pct}%`, height: '100%', borderRadius: 999, background: color, transition: 'width 0.3s ease' }} />
                            </div>
                            <span className="mono" style={{ fontSize: '0.79rem', fontWeight: 700, color, textAlign: 'right' }}>
                              {val.toFixed(4)}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Model Reaction Pivot Table */}
          <div className="card">
            <div className="card-header">
              <h4 className="card-title">Complete Cross-Dataset Model Reaction Matrix ({metric.toUpperCase()})</h4>
            </div>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Family</th>
                    {datasetOrder.map((d) => (
                      <th key={d.id}>{d.name}</th>
                    ))}
                    <th>Spread (Max - Min)</th>
                  </tr>
                </thead>
                <tbody>
                  {uniqueModels.map((modelName) => {
                    const rows = data.model_reaction.filter((r) => r.model === modelName);
                    const vals = datasetOrder
                      .map((d) => rows.find((r) => r.dataset_id === d.id)?.[metric])
                      .filter((v): v is number => typeof v === 'number');
                    const spread = vals.length >= 2 ? Math.max(...vals) - Math.min(...vals) : 0;
                    return (
                      <tr key={modelName} className={modelName.includes('QFE-XGB') || modelName.includes('Actor-Critic') ? 'highlight-row' : ''}>
                        <td style={{ fontWeight: 700 }}>{modelName}</td>
                        <td><span className="badge badge-ocean">{rows[0]?.family}</span></td>
                        {datasetOrder.map((d) => {
                          const m = rows.find((r) => r.dataset_id === d.id);
                          return (
                            <td key={d.id} className="mono">
                              {m ? m[metric].toFixed(4) : '—'}
                            </td>
                          );
                        })}
                        <td className="mono" style={{ fontWeight: 700, color: spread > 0.1 ? '#b45309' : '#0f766e' }}>
                          {spread.toFixed(4)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
