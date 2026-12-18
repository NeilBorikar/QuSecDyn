export interface SampleEvent {
  index: number;
  id: string;
  target: string;
  attack_label: string;
  raw_attack_type: string;
  binary_label: number;
  qubit_count: number;
  gate_depth: number;
  measurement_error_rate: number;
  noise_level: number;
  cpu_time_sim_sec: number;
  dataset_payload_size_kb: number;
  grover_iterations: number;
  shor_cycle_count: number;
  model_confidence_before: number;
  model_confidence_after: number;
  success_prob: number;
}

export interface DatasetMeta {
  id: string;
  name: string;
  description: string;
  source: 'built-in' | 'uploaded';
  total_events: number;
  attack_events: number;
  benign_events: number;
  attack_rate_pct: number;
  mean_noise: number;
  targets_count: number;
  class_counts: Record<string, number>;
}

export interface HealthResponse {
  status: string;
  active_dataset_id?: string;
  dataset_name: string;
  total_events: number;
  attack_events: number;
  benign_events: number;
  class_counts: Record<string, number>;
  targets: string[];
  sample_events: SampleEvent[];
  datasets?: DatasetMeta[];
  cached_objectives: string[];
}

export interface DatasetProfileRow {
  dataset_id: string;
  dataset_name: string;
  rows: number;
  attack_rate_pct: number;
  mean_noise: number;
  mean_qubits: number;
  mean_gate_depth: number;
  targets_count: number;
}

export interface ModelReactionRow {
  dataset_id: string;
  dataset_name: string;
  model: string;
  family: string;
  accuracy: number;
  f1: number;
  roc_auc: number;
  mcc: number;
}

export interface ObjectiveReactionRow {
  dataset_id: string;
  dataset_name: string;
  obj1_grover_p: number;
  obj2_rl_f1: number;
  obj2_rl_acc: number;
  obj3_qcri_auc: number;
  obj3_delta_f1_pp: number;
  obj4_qfexgb_f1: number;
  obj4_alpha: number;
  obj4_mean_pmrs: number;
  top_shap_feature: string;
}

export interface CrossDatasetComparisonResponse {
  dataset_profiles: DatasetProfileRow[];
  model_reaction: ModelReactionRow[];
  objective_summary: ObjectiveReactionRow[];
  runtime_sec: number;
}

export interface Objective1Response {
  dataset_id?: string;
  dataset_name?: string;
  noise_source?: string;
  dataset_circuit_profile?: {
    dataset_name: string;
    mean_qubit_count: number;
    mean_gate_depth: number;
    mean_noise_level: number;
    mean_measurement_error: number;
    mean_success_prob: number;
  } | null;
  selected_grover: {
    n_qubits: number;
    search_space: number;
    marked_state: string;
    iterations: number;
    gates: number;
    depth: number;
    noise_p: number;
    p_success: number;
    p_classical: number;
    gaag: number;
    log2_gaag: number;
    distribution: Array<{ state: string; probability: number; is_marked: boolean }>;
  };
  selected_shor: {
    N: number;
    a: number;
    true_period: number;
    found_period: number;
    factors: number[];
    qubits: number;
    gates: number;
    depth: number;
    noise_p: number;
    p_correct_period: number;
    distribution: Array<{ state_k: number; probability: number }>;
  };
  grover_validation: Array<{
    n_qubits: number;
    search_space: number;
    noise_p: number;
    iterations: number;
    gates: number;
    depth: number;
    p_sim: number;
    p_theory_ideal: number;
    log2_gaag: number;
    chi2_p: number;
  }>;
  shor_validation: Array<{
    N: number;
    valid_bases: number;
    sample_period_r: number;
    sample_factors: string;
    qubits_used: number;
    period_recovery_rate: number;
    mean_single_shot_p: number;
  }>;
  noise_hypothesis: {
    test: string;
    success_ideal: number;
    success_noisy: number;
    z_statistic: number;
    p_value: number;
    validated: boolean;
  };
  paper2_table: Array<{ parameter: string; shor: string; grover: string }>;
  q_budget: number;
  runtime_sec: number;
}

export interface Objective2Response {
  qrkep: {
    secure_channel: boolean;
    protocol: string;
    qber: number;
    qber_threshold: number;
    session_key_id: string;
    key_entropy_bits: number;
    refresh_cycle_sec: number;
    status: string;
  };
  episodes_run: number;
  quantum_risk_summary: { mean: number; min: number; max: number; std: number };
  rl_history: Array<{ episode: number; total_reward: number; accuracy: number }>;
  rl_binary_metrics: {
    accuracy: number;
    precision: number;
    recall: number;
    f1: number;
    specificity: number;
    roc_auc: number;
    mcc: number;
    kappa: number;
    mse: number;
    confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
  };
  rl_multiclass_metrics: {
    accuracy: number;
    precision_macro: number;
    recall_macro: number;
    f1_macro: number;
    mcc: number;
    kappa: number;
    labels: string[];
    confusion_matrix: number[][];
    per_class: Array<{
      class_name: string;
      precision: number;
      recall: number;
      f1: number;
      support: number;
    }>;
  };
  model_comparison: Array<{
    model: string;
    family: string;
    accuracy: number;
    precision: number;
    recall: number;
    f1: number;
    roc_auc: number;
    mcc: number;
  }>;
  qml_training_curves: {
    VQC: Array<{ epoch: number; loss: number; accuracy: number }>;
    QCNN: Array<{ epoch: number; loss: number; accuracy: number }>;
  };
  nisq_noise_sweep: Array<{ model: string; noise_p: number; f1: number }>;
  runtime_sec: number;
}

export interface Objective3Response {
  q_budget: number;
  backend_fidelity: number;
  weights: { w1_spts: number; w2_gaag: number; w3_nisq: number };
  primitives: Array<{
    primitive: string;
    algorithm: string;
    key_bits: number;
    pq_security_bits: number;
    q_needed: number;
    spts: number;
    gaag_n: number;
    log2_gaag: number;
    nisq_penalty: number;
    qcri: number;
    E1_SP800_57: number;
    E2_vuln_flag: number;
    E3_keylength_rule: number;
  }>;
  target_breakdown: Array<{
    target: string;
    algorithm: string;
    key_bits: number;
    event_count: number;
    attack_rate_pct: number;
    spts: number;
    gaag_n: number;
    qcri: number;
  }>;
  monotonicity: {
    aes_key_sizes: number[];
    aes_qcri: number[];
    decreasing_in_symmetric_key: boolean;
    rsa_budgets: number[];
    rsa_qcri: number[];
    non_decreasing_in_qubit_budget: boolean;
  };
  construct_validity: Array<{ measure: string; spearman_rho_vs_pq_bits: number; p_value: number }>;
  event_discrimination: Array<{ measure: string; roc_auc: number; ci_low: number; ci_high: number }>;
  incremental_value: Array<{ configuration: string; f1: number; roc_auc: number; mcc: number }>;
  weight_sensitivity: {
    replicates: number;
    median_rank_rho: number;
    p05_rank_rho: number;
    min_rank_rho: number;
  };
  landscape: {
    key_sizes: number[];
    rows: Array<{ q_budget: number; scores: number[] }>;
  };
  runtime_sec: number;
}

export interface Objective4Response {
  holdout_metrics: {
    accuracy: number;
    precision: number;
    recall: number;
    f1: number;
    roc_auc: number;
    mcc: number;
    kappa: number;
  };
  holdout_confusion_matrix: { tn: number; fp: number; fn: number; tp: number };
  multiclass_metrics: { accuracy: number; f1_macro: number; mcc: number };
  learned_alpha: number;
  alpha_curve: Array<{ alpha: number; f1: number }>;
  ablation_comparison: Array<{
    model: string;
    family: string;
    accuracy: number;
    f1: number;
    roc_auc: number;
    mcc: number;
  }>;
  mcnemar_test: {
    comparator: string;
    proposed_only_correct: number;
    baseline_only_correct: number;
    chi2: number;
    p_value: number;
  };
  shap_importance: Array<{ feature: string; family: string; importance: number }>;
  family_shares: Array<{ family: string; share_pct: number; total_importance: number }>;
  pmrs_summary: {
    mean_pmrs: number;
    median_pmrs: number;
    band_counts: Record<string, number>;
  };
  asset_migration_plan: Array<{
    target: string;
    algorithm: string;
    events: number;
    observed_attack_pct: number;
    mean_qcri: number;
    mean_pmrs: number;
    risk_band: string;
    recommended_pqc: string;
    urgency: string;
  }>;
  runtime_sec: number;
}

export interface EventAnalysisResponse {
  event_id: string;
  target: string;
  crypto_algorithm: string;
  ground_truth_binary: number;
  ground_truth_attack: string;
  attack_probability: number;
  pmrs_score: number;
  quantum_risk_scalar: number;
  rl_defense_action: string;
  qcri: {
    algorithm: string;
    key_bits: number;
    q_budget: number;
    backend_fidelity: number;
    q_needed: number;
    SPTS: number;
    log2_GAAG: number;
    GAAG_n: number;
    NISQ_penalty: number;
    QCRI: number;
  };
  z_qml: number[];
  pqc_recommendation: {
    risk_band: string;
    recommended_pqc: string;
    urgency: string;
    rationale: string;
  };
}
