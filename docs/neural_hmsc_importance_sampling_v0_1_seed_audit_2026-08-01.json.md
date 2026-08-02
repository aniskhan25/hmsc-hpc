{
  "audit_date": "2026-08-01",
  "base_commit": "ba45b5e36abc4151804f0524a2566c2db7bd3658",
  "branch": "feature/neural-transport-hmsc",
  "decision": "reserve_fresh_blocks_without_opening",
  "ledger_search_roots": [
    "docs",
    "examples",
    "tests",
    "pyhmsc",
    "hmsc"
  ],
  "prior_ledger_prefixes_audited_through": "719M/791M/792M neural-transport blocks plus all nine-digit literals in the search roots",
  "protocol": "neural_hmsc_importance_sampling_v0_1",
  "simulation_generation_called": false,
  "mcmc_generation_called": false,
  "scheduler_submission_performed": false,
  "artifact_output_created": false,
  "all_reserved_blocks_opened": false,
  "blocks": {
    "disposable_training_contexts": {
      "range": [810000001, 810000009],
      "count": 9,
      "opened": false
    },
    "disposable_training_teacher_chain_seeds": {
      "range": [810100001, 810100036],
      "count": 36,
      "opened": false
    },
    "disposable_validation_contexts": {
      "range": [810200001, 810200009],
      "count": 9,
      "opened": false
    },
    "production_training_contexts": {
      "range": [811000001, 811000072],
      "count": 72,
      "opened": false
    },
    "production_training_teacher_chain_seeds": {
      "range": [811100001, 811100288],
      "count": 288,
      "opened": false
    },
    "fixed_validation_contexts": {
      "range": [812000001, 812000027],
      "count": 27,
      "opened": false
    },
    "fixed_validation_teacher_chain_seeds": {
      "range": [812100001, 812100108],
      "count": 108,
      "opened": false
    },
    "reserved_evaluation_contexts": {
      "range": [813000001, 813000027],
      "count": 27,
      "opened": false
    },
    "reserved_evaluation_teacher_chain_seeds": {
      "range": [813100001, 813100108],
      "count": 108,
      "opened": false
    },
    "flow_network_and_shuffle_seeds": {
      "values": [810900001, 810900002],
      "count": 2,
      "opened": false
    }
  },
  "role_rules": {
    "disposable": "plumbing, finite optimization, oracle-parity, and seal verification only; cannot select architecture or gates",
    "production_training": "fit the frozen flow proposal by maximum likelihood on teacher draws only",
    "fixed_validation": "first ESS/Pareto-k, parity, and efficiency decision; cannot modify the candidate",
    "reserved_evaluation": "one-shot confirmation opened only after every fixed-validation gate passes",
    "realdata": "frozen Whittaker confirmation opened only after reserved evaluation passes; outcomes cannot train or select",
    "flow_network_and_shuffle": "candidate initialization and deterministic corpus order only"
  },
  "retired_and_forbidden": {
    "generative_iid_v2": [511000001, 515000324],
    "neural_transport_hmsc_v0_1": [711000001, 719900002],
    "reason": "sealed by other protocols and never reusable by this one"
  },
  "freshness_check": {
    "prefixes": [810, 811, 812, 813],
    "all_absent_before_this_audit": true,
    "replacement_after_opening_forbidden": true,
    "cross_role_reuse_forbidden": true
  }
}
