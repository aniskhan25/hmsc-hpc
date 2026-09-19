{
  "audit_date": "2026-09-19",
  "base_commit": "b0c702b2bcbf90bc2ab299902fbe9e62e81080b2",
  "branch": "feature/neural-transport-hmsc",
  "decision": "reserve_fresh_blocks_without_opening",
  "ledger_search_roots": [
    "docs",
    "examples",
    "tests",
    "pyhmsc",
    "hmsc"
  ],
  "prior_ledger_prefixes_audited_through": "511M/711M-719M/791M-792M/810M-813M/820M-823M/830M/840M blocks plus all nine-digit literals in the search roots",
  "protocol": "neural_hmsc_eta_lambda_hmc_v0_1",
  "predecessor_protocol": "neural_hmsc_eta_lambda_joint_proposal_v0_1",
  "predecessor_status": "closed_two_independence_mh_failures_no_further_redesign_permitted",
  "no_trained_component": true,
  "gradient_validation_status": "not_started",
  "disposable_gate_blocked_on_gradient_validation": true,
  "scheduler_submission_performed": false,
  "artifact_output_created": false,
  "all_reserved_blocks_opened": false,
  "blocks": {
    "hmc_disposable_gate_contexts": {
      "range": [850000001, 850000008],
      "count": 8,
      "opened": false,
      "note": "small-scale, cheap correctness validation only -- no training corpus, no proposal network to fit, so this role does not need the predecessor's pretraining-plumbing scope; validates stationarity (no-drift when the HMC move is a no-op check) and basic step-size/acceptance behavior at small scale before any real evaluation"
    },
    "hmc_disposable_gate_reference_chain_seeds": {
      "range": [850100001, 850100032],
      "count": 32,
      "opened": false,
      "note": "8 contexts x 4 chains, matching Milestone 0's own 4-chains-per-context convention at small scale"
    },
    "fixed_validation_contexts": {
      "range": [850200001, 850200027],
      "count": 27,
      "opened": false,
      "note": "same 27-context panel size as neural_hmsc_flow_transport_v0_1 and neural_hmsc_eta_lambda_joint_proposal_v0_1's own (never-opened) fixed_validation_contexts block"
    },
    "fixed_validation_teacher_chain_seeds": {
      "range": [850300001, 850300216],
      "count": 216,
      "opened": false,
      "note": "27 contexts x 8 chains/context, matching the predecessor's own doubled-from-4 convention for this specific (known slow-mixing) block"
    },
    "reserved_evaluation_contexts": {
      "range": [850400001, 850400027],
      "count": 27,
      "opened": false
    },
    "reserved_evaluation_teacher_chain_seeds": {
      "range": [850500001, 850500216],
      "count": 216,
      "opened": false
    },
    "hmc_momentum_sampling_seeds": {
      "range": [850600001, 850600100],
      "count": 100,
      "opened": false,
      "note": "HMC's own per-run momentum-resampling seed (tfp.mcmc.HamiltonianMonteCarlo/sample_chain's `seed` argument) -- one per (context, chain) run across the disposable gate, fixed validation, and reserved evaluation stages; not a target-distribution parameter, analogous to the predecessor's mh_proposal_sampling_seed role"
    }
  },
  "role_rules": {
    "gradient_and_kernel_validation": "purely mechanical/mathematical (autodiff correctness, finite-difference cross-check, basic sample_chain smoke test against the already-validated eta_lambda_exact_conditional_log_target oracle, reused unchanged); uses only non-ledger fixtures below one million, not part of this ledger",
    "hmc_disposable_gate": "cheap small-scale correctness and step-size/acceptance-behavior validation only; cannot select the real evaluation's step-size/leapfrog-count defaults outright, only bound a reasonable starting range; blocked until gradient/kernel validation passes",
    "fixed_validation": "first real acceptance-rate, parity, and efficiency decision for this candidate on Eta/Lambda only; cannot modify the candidate",
    "reserved_evaluation": "one-shot confirmation opened only after every fixed-validation gate passes",
    "hmc_momentum_sampling": "HMC's own stochastic momentum-resampling seed only; not a target-distribution parameter"
  },
  "gold_standard_reference_reuse": {
    "decision": "reuse_predecessor_artifact_no_new_seed",
    "source": "docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_gold_standard_escalation_result_2026-09-16.md",
    "source_job": 22087332,
    "source_seeds": {
      "dataset_seed": 501,
      "chain_seeds_range": [511, 518]
    },
    "sweep_budget": 360000,
    "justification": "the gold-standard-reference chains are pure classical MCMC ground truth for this protocol's frozen model scope (unchanged: 100 sites, 30 species, nf=4, spatial_full, probit), independent of which candidate mechanism is later scored against them -- not this candidate's own evaluation data. Reusing the already-computed chains (fingerprint-verified against a freshly-regenerated dataset at seed 501, matching how the per-factor block redesign reused its training corpus) avoids a duplicate ~8h40m compute cost for identical ground truth. No seed from the 840M ledger is claimed, opened, or reused as this protocol's own random-number source -- only the resulting posterior draws are read from disk, exactly as the per-factor redesign read (not re-sampled) job 21910928's teacher corpus."
  },
  "retired_and_forbidden": {
    "generative_iid_v2": [511000001, 515000324],
    "neural_transport_hmsc_v0_1": [711000001, 719900002],
    "neural_hmsc_importance_sampling_v0_1": [810000001, 813100108],
    "neural_hmsc_flow_transport_v0_1": [820000001, 823100108],
    "neural_hmsc_targeted_block_v0_1": [830000001, 830100032],
    "neural_hmsc_eta_lambda_joint_proposal_v0_1": [840000001, 840900003],
    "reason": "sealed by other protocols (the closed neural candidates by terminal fixed-validation failure or, for eta_lambda_joint_proposal_v0_1, by two consecutive independence-M-H acceptance-calibration failures) and never reusable by this one. eta_lambda_joint_proposal_v0_1's own reserved_evaluation block (840600M/840700M) was never opened and stays sealed -- it was scoped to that closed candidate's own mechanism, not transferable to this new one."
  },
  "freshness_check": {
    "prefixes": [850],
    "all_absent_before_this_audit": true,
    "replacement_after_opening_forbidden": true,
    "cross_role_reuse_forbidden": true
  }
}
