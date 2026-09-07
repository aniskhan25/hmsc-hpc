{
  "audit_date": "2026-09-07",
  "base_commit": "18be6e67560cf4283b95dc42452f8dd36462e67a",
  "branch": "feature/neural-transport-hmsc",
  "decision": "reserve_fresh_blocks_without_opening",
  "ledger_search_roots": [
    "docs",
    "examples",
    "tests",
    "pyhmsc",
    "hmsc"
  ],
  "prior_ledger_prefixes_audited_through": "511M/711M-719M/791M-792M/810M-813M/820M-823M blocks plus all nine-digit literals in the search roots",
  "protocol": "neural_hmsc_targeted_block_v0_1",
  "simulation_generation_called": false,
  "mcmc_generation_called": false,
  "scheduler_submission_performed": false,
  "artifact_output_created": false,
  "all_reserved_blocks_opened": false,
  "blocks": {
    "diagnostic_dataset_contexts": {
      "range": [830000001, 830000003],
      "count": 3,
      "opened": false
    },
    "diagnostic_mcmc_chain_seeds": {
      "range": [830100001, 830100016],
      "count": 16,
      "opened": false
    }
  },
  "role_rules": {
    "diagnostic_dataset_contexts": "one simulate_spatial_latent_effect_dataset call per reserved context seed only",
    "diagnostic_mcmc_chain_seeds": "one HmscModel.sample(chains=1) call per reserved chain seed only; no neural component involved at any point in this protocol"
  },
  "retired_and_forbidden": {
    "generative_iid_v2": [511000001, 515000324],
    "neural_transport_hmsc_v0_1": [711000001, 719900002],
    "neural_hmsc_importance_sampling_v0_1": [810000001, 813100108],
    "neural_hmsc_flow_transport_v0_1": [820000001, 823100108],
    "reason": "sealed by other protocols (the latest two closed by terminal fixed-validation failure) and never reusable by this one"
  },
  "freshness_check": {
    "prefixes": [830],
    "all_absent_before_this_audit": true,
    "replacement_after_opening_forbidden": true,
    "cross_role_reuse_forbidden": true
  }
}
