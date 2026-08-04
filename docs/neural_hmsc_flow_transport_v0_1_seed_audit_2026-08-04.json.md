{
  "audit_date": "2026-08-04",
  "base_commit": "a29e09fb0ca18cde52ec987b0a58bc6ad020e9a8",
  "branch": "feature/neural-transport-hmsc",
  "decision": "reserve_fresh_blocks_without_opening",
  "ledger_search_roots": [
    "docs",
    "examples",
    "tests",
    "pyhmsc",
    "hmsc"
  ],
  "prior_ledger_prefixes_audited_through": "511M/711M-719M/791M-792M/810M-813M blocks plus all nine-digit literals in the search roots",
  "protocol": "neural_hmsc_flow_transport_v0_1",
  "simulation_generation_called": false,
  "mcmc_generation_called": false,
  "scheduler_submission_performed": false,
  "artifact_output_created": false,
  "all_reserved_blocks_opened": false,
  "blocks": {
    "disposable_training_contexts": {
      "range": [820000001, 820000009],
      "count": 9,
      "opened": false
    },
    "disposable_training_teacher_chain_seeds": {
      "range": [820100001, 820100036],
      "count": 36,
      "opened": false
    },
    "production_training_contexts": {
      "range": [821000001, 821000072],
      "count": 72,
      "opened": false
    },
    "production_training_teacher_chain_seeds": {
      "range": [821100001, 821100288],
      "count": 288,
      "opened": false
    },
    "fixed_validation_contexts": {
      "range": [822000001, 822000027],
      "count": 27,
      "opened": false
    },
    "fixed_validation_teacher_chain_seeds": {
      "range": [822100001, 822100108],
      "count": 108,
      "opened": false
    },
    "reserved_evaluation_contexts": {
      "range": [823000001, 823000027],
      "count": 27,
      "opened": false
    },
    "reserved_evaluation_teacher_chain_seeds": {
      "range": [823100001, 823100108],
      "count": 108,
      "opened": false
    },
    "flow_network_and_shuffle_seeds": {
      "values": [820900001, 820900002],
      "count": 2,
      "opened": false
    },
    "hmc_momentum_and_warmup_seeds": {
      "values": [820900003, 820900004],
      "count": 2,
      "opened": false
    }
  },
  "role_rules": {
    "disposable": "plumbing, finite optimization, oracle-parity, augmented-ODE-Jacobian-parity, and seal verification only; cannot select architecture or gates",
    "production_training": "fit the frozen encoder and flow-matching vector field by conditional flow matching only",
    "fixed_validation": "first ESS/acceptance, parity, and efficiency decision; cannot modify the candidate",
    "reserved_evaluation": "one-shot confirmation opened only after every fixed-validation gate passes",
    "realdata": "frozen Whittaker confirmation opened only after reserved evaluation passes; outcomes cannot train or select",
    "flow_network_and_shuffle": "candidate initialization and deterministic corpus order only",
    "hmc_momentum_and_warmup": "HMC momentum resampling and dual-averaging step-size adaptation only; not a target-distribution parameter"
  },
  "retired_and_forbidden": {
    "generative_iid_v2": [511000001, 515000324],
    "neural_transport_hmsc_v0_1": [711000001, 719900002],
    "neural_hmsc_importance_sampling_v0_1": [810000001, 813100108],
    "reason": "sealed by other protocols (the last one closed by terminal fixed-validation failure) and never reusable by this one"
  },
  "freshness_check": {
    "prefixes": [820, 821, 822, 823],
    "all_absent_before_this_audit": true,
    "replacement_after_opening_forbidden": true,
    "cross_role_reuse_forbidden": true
  }
}
