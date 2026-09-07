{
  "audit_date": "2026-09-07",
  "base_commit": "8d4b379f90af93662ce8e18681218a8a2ea9c808",
  "branch": "feature/neural-transport-hmsc",
  "decision": "reserve_fresh_blocks_without_opening",
  "ledger_search_roots": [
    "docs",
    "examples",
    "tests",
    "pyhmsc",
    "hmsc"
  ],
  "prior_ledger_prefixes_audited_through": "511M/711M-719M/791M-792M/810M-813M/820M-823M/830M blocks plus all nine-digit literals in the search roots",
  "protocol": "neural_hmsc_eta_lambda_joint_proposal_v0_1",
  "milestone_1a_status": "not_started",
  "milestone_1b_blocked_on_1a": true,
  "simulation_generation_called": false,
  "mcmc_generation_called": false,
  "scheduler_submission_performed": false,
  "artifact_output_created": false,
  "all_reserved_blocks_opened": false,
  "blocks": {
    "disposable_training_contexts": {
      "range": [840000001, 840000009],
      "count": 9,
      "opened": false
    },
    "disposable_training_teacher_chain_seeds": {
      "range": [840100001, 840100072],
      "count": 72,
      "opened": false,
      "note": "up to 8 chains/context, double Milestone 0's 4, per the coverage mitigation in the Frozen Training Objective section"
    },
    "production_training_contexts": {
      "range": [840200001, 840200072],
      "count": 72,
      "opened": false
    },
    "production_training_teacher_chain_seeds": {
      "range": [840300001, 840300576],
      "count": 576,
      "opened": false
    },
    "fixed_validation_contexts": {
      "range": [840400001, 840400027],
      "count": 27,
      "opened": false
    },
    "fixed_validation_teacher_chain_seeds": {
      "range": [840500001, 840500216],
      "count": 216,
      "opened": false
    },
    "reserved_evaluation_contexts": {
      "range": [840600001, 840600027],
      "count": 27,
      "opened": false
    },
    "reserved_evaluation_teacher_chain_seeds": {
      "range": [840700001, 840700216],
      "count": 216,
      "opened": false
    },
    "gold_standard_reference_chain_seeds": {
      "range": [840800001, 840800108],
      "count": 108,
      "opened": false,
      "note": "new role, not present in any prior protocol on this branch -- Eta/Lambda's own classical chain is slow-mixing, so Fixed Validation needs its own deliberately long, independently-seeded reference rather than reusing a short one"
    },
    "flow_network_and_shuffle_seeds": {
      "values": [840900001, 840900002],
      "count": 2,
      "opened": false
    },
    "mh_proposal_sampling_seed": {
      "values": [840900003],
      "count": 1,
      "opened": false
    }
  },
  "role_rules": {
    "milestone_1a_oracle_validation": "purely classical/mathematical, non-neural; uses only non-ledger fixtures below one million, not part of this ledger",
    "disposable": "plumbing, finite optimization, oracle-parity, and seal verification only; cannot select architecture or gates; blocked until Milestone 1a's oracle passes its own parity checks",
    "production_training": "fit the frozen encoder and flow-matching vector field by conditional flow matching only",
    "fixed_validation": "first M-H acceptance, parity, and efficiency decision on Eta/Lambda only; cannot modify the candidate",
    "reserved_evaluation": "one-shot confirmation opened only after every fixed-validation gate passes",
    "gold_standard_reference": "Fixed-Validation and Reserved-Evaluation ground truth for Eta/Lambda only; sized by the same empirical escalation procedure as production teacher chains, not a fixed sweep count assumed here",
    "flow_network_and_shuffle": "candidate initialization and deterministic corpus order only",
    "mh_proposal_sampling": "Metropolis-Hastings proposal sampling only; not a target-distribution parameter"
  },
  "retired_and_forbidden": {
    "generative_iid_v2": [511000001, 515000324],
    "neural_transport_hmsc_v0_1": [711000001, 719900002],
    "neural_hmsc_importance_sampling_v0_1": [810000001, 813100108],
    "neural_hmsc_flow_transport_v0_1": [820000001, 823100108],
    "neural_hmsc_targeted_block_v0_1": [830000001, 830100032],
    "reason": "sealed by other protocols (the closed neural candidates by terminal fixed-validation failure; targeted_block_v0_1 by its own completed diagnostic) and never reusable by this one"
  },
  "freshness_check": {
    "prefixes": [840],
    "all_absent_before_this_audit": true,
    "replacement_after_opening_forbidden": true,
    "cross_role_reuse_forbidden": true
  }
}
