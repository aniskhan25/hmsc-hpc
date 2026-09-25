{
  "audit_date": "2026-09-24",
  "base_commit": "8ddc64b",
  "branch": "feature/neural-transport-hmsc",
  "decision": "reserve_fresh_blocks_without_opening",
  "protocol": "generative_neural_hmsc_iid_probit_v3_plain_elbo",
  "predecessor_protocol": "generative_neural_hmsc_iid_probit_v2_orbit",
  "predecessor_status": "closed_terminal_non_finite_gradient_see_closure_audit_2026-08-01",
  "authorizing_review": "docs/generative_neural_hmsc_iid_v3_go_no_go_review_2026-09-24.md",
  "ledger_search_roots": [
    "docs",
    "examples",
    "tests",
    "pyhmsc",
    "hmsc"
  ],
  "freshness_scan": {
    "method": "grep for all 9-digit literals with prefixes in {5xx,7xx,8xx} across ledger_search_roots, cross-checked against context",
    "confirmed_used_prefixes": [
      "501-505", "511-515", "591-594",
      "711-719", "791-792",
      "810-813", "820-823", "830", "840", "850"
    ],
    "false_positives_excluded": [
      "833, 845, 887 -- substrings of SHA-256 hash literals at a boundary, not seed reservations, confirmed absent when searched directly as full 9-digit tokens"
    ],
    "non_ledger_large_seed_noted_not_reserved": {
      "value": 881501001,
      "source": "docs/generative_neural_hmsc_iid_v1_501m_validation_2026-07-28.md",
      "note": "explicitly labelled 'ordinary_smoke_seed'/'ordinary non-ledger seed' in its own source document, not a ledger reservation -- not treated as claiming the 881 prefix"
    },
    "chosen_prefix": 851,
    "all_851_absent_before_this_audit": true
  },
  "corpus_design_reused_from_predecessor": {
    "source": "docs/generative_neural_hmsc_iid_v2_seed_reaudit_2026-07-31.json.md",
    "reused": "production/evaluation panel size (324 communities) and disposable-stage factorial count (18), both validated choices for this exact frozen model scope (unchanged from v1/v2: 24-96 sites, 12-75 species, iid, nf=2) -- not re-derived, since the scope itself is not changing.",
    "not_reused": "v2's own 511M-515M/593M-594M seed values themselves (sealed, retired, never claimed here) and its three-way-split reserved-evaluation design (513M/514M/515M) -- simplified here to a single reserved_evaluation block, matching the more recent eta_lambda protocol family's own established one-shot-confirmation convention on this branch."
  },
  "blocks": {
    "disposable_training_contexts": {
      "range": [851000001, 851000018],
      "count": 18,
      "opened": false,
      "note": "18-cell factorial (3 loading strata x 3 prevalence strata x 2 covariate shapes), matching v1/v2's own disposable-stage convention -- mechanics/finite-optimization validation only, not statistical evaluation"
    },
    "disposable_validation_contexts": {
      "range": [851100001, 851100018],
      "count": 18,
      "opened": false
    },
    "production_training_contexts": {
      "range": [851200001, 851200324],
      "count": 324,
      "opened": false,
      "note": "same panel size as v1/v2's own production_training block for this exact model scope"
    },
    "fixed_validation_contexts": {
      "range": [851300001, 851300324],
      "count": 324,
      "opened": false,
      "note": "for the network-only gates that use the simulator's own known ground truth (marginal, association, joint-vs-truth, predictive/SBC) -- no paired MCMC needed for these"
    },
    "fixed_validation_mcmc_comparator_contexts": {
      "range": [851310001, 851310027],
      "count": 27,
      "opened": false,
      "note": "a dedicated, smaller subset (matching the eta_lambda protocol family's own 27-context real-evaluation panel convention) for the MCMC-comparator gate specifically -- real classical MCMC chains are expensive, so this gate is scored on a bounded panel, not the full 324"
    },
    "fixed_validation_mcmc_comparator_chain_seeds": {
      "range": [851320001, 851320108],
      "count": 108,
      "opened": false,
      "note": "27 contexts x 4 chains, using the already-retained exact-model MCMC comparator infrastructure from this branch's earlier work (per the closure audit's 'Retain As Reusable Infrastructure' list) -- no new comparator implementation"
    },
    "reserved_evaluation_contexts": {
      "range": [851400001, 851400324],
      "count": 324,
      "opened": false
    },
    "reserved_evaluation_mcmc_comparator_contexts": {
      "range": [851410001, 851410027],
      "count": 27,
      "opened": false
    },
    "reserved_evaluation_mcmc_comparator_chain_seeds": {
      "range": [851420001, 851420108],
      "count": 108,
      "opened": false
    },
    "model_and_shuffle_seeds": {
      "values": [851900001, 851900002],
      "count": 2,
      "opened": false,
      "note": "network initialization and training data order only, matching the eta_lambda protocol family's own network_seed/shuffle_seed convention"
    }
  },
  "role_rules": {
    "disposable_training_contexts": "finite-optimization and mechanics validation only; cannot select architecture, loss form, or gate thresholds; blocked until the go/no-go review's own non-ledger stress evidence (already gathered) is consistent with proceeding",
    "disposable_validation_contexts": "heldout check on the same disposable-stage question, not a statistical evaluation",
    "production_training_contexts": "fit the encoder (Student-t global block + O(2)-orbit latent block) via plain multi-sample ELBO only, per generative_iid_v3.py -- no refinement, no importance weighting",
    "fixed_validation_contexts": "first statistical decision on marginal, association, joint-vs-truth, and predictive gates; cannot modify the candidate",
    "fixed_validation_mcmc_comparator_contexts": "MCMC-comparator gate only; reuses the existing exact-model MCMC comparator unchanged",
    "reserved_evaluation_contexts": "one-shot confirmation opened only after every Fixed Validation gate passes",
    "model_and_shuffle_seeds": "candidate initialization and deterministic corpus order only; not a target-distribution parameter"
  },
  "retired_and_forbidden": {
    "generative_iid_v1": [501000001, 505000001],
    "generative_iid_v1_and_v2_shared": [511000001, 515000324],
    "generative_iid_v2_disposable": [591000001, 594000018],
    "neural_transport_hmsc_v0_1": [711000001, 719900002],
    "neural_hmsc_importance_sampling_v0_1": [810000001, 813100108],
    "neural_hmsc_flow_transport_v0_1": [820000001, 823100108],
    "neural_hmsc_targeted_block_v0_1": [830000001, 830100032],
    "neural_hmsc_eta_lambda_joint_proposal_v0_1": [840000001, 840900003],
    "neural_hmsc_eta_lambda_hmc_v0_1": [850000001, 850700216],
    "reason": "sealed by other protocols (closed candidates by terminal fixed-validation or optimization failure, targeted_block_v0_1 by its own completed diagnostic) and never reusable by this one. Per the closure audit, 511M-515M specifically must never be reused to make this new candidate appear independent."
  },
  "freshness_check": {
    "prefixes": [851],
    "all_absent_before_this_audit": true,
    "replacement_after_opening_forbidden": true,
    "cross_role_reuse_forbidden": true
  }
}
