{
  "amendment_date": "2026-09-07",
  "amends": "docs/neural_hmsc_targeted_block_v0_1_seed_audit_2026-09-07.json.md",
  "base_commit": "1e7222fb730a81f21cebcb93fc040efceb4fac6f",
  "branch": "feature/neural-transport-hmsc",
  "protocol": "neural_hmsc_targeted_block_v0_1",
  "reason": "The Milestone 0 diagnostic run under the original seed audit (context seeds 830000001-830000003, chain seeds 830100001-830100012) produced an ambiguous_finding (docs/neural_hmsc_targeted_block_v0_1_diagnostic_result_2026-09-07.md): Lambda and Eta tied within 1.08x, short of the frozen 3.0x separation margin. The preregistration's own Frozen Decision Rule section explicitly prescribes re-running with more datasets for this exact outcome ('recommends re-running with more datasets (increase N_DIAGNOSTIC_DATASETS) before any Milestone 1 decision'), and the Stop Rules section does not forbid this -- only 'the frozen sweep budget, tracked-block list, or decision-rule thresholds' are frozen against post-hoc adjustment; the dataset count is explicitly not one of them. The original audit reserved only 3 context seeds (no headroom) and 16 chain seeds (headroom for exactly one more dataset) -- insufficient for a meaningful re-run. This amendment reserves additional seeds for exactly that prescribed step, changing nothing else: not the model scope, sweep budget, tracked-block list, or decision-rule thresholds.",
  "decision": "reserve_additional_fresh_seeds_for_prescribed_rerun_without_opening",
  "ledger_search_roots": [
    "docs",
    "examples",
    "tests",
    "pyhmsc",
    "hmsc"
  ],
  "additional_blocks": {
    "diagnostic_dataset_contexts_extension": {
      "range": [830000004, 830000008],
      "count": 5,
      "opened": false
    },
    "diagnostic_mcmc_chain_seeds_extension": {
      "range": [830100017, 830100032],
      "count": 16,
      "opened": false
    }
  },
  "combined_view_after_amendment": {
    "diagnostic_dataset_contexts": {
      "ranges": [[830000001, 830000003], [830000004, 830000008]],
      "total_count": 8
    },
    "diagnostic_mcmc_chain_seeds": {
      "ranges": [[830100001, 830100016], [830100017, 830100032]],
      "total_count": 32,
      "note": "830100013-830100016 were reserved but unopened headroom from the original audit; opened now as part of the 4th dataset under this amendment, alongside the newly reserved 830100017-830100032 for datasets 5-8."
    }
  },
  "role_rules": {
    "diagnostic_dataset_contexts_extension": "one simulate_spatial_latent_effect_dataset call per reserved context seed only, identical model scope to the original 3 datasets",
    "diagnostic_mcmc_chain_seeds_extension": "one HmscModel.sample(chains=1) call per reserved chain seed only; no neural component involved at any point in this protocol"
  },
  "unchanged_from_original_preregistration": [
    "frozen model scope (100 sites, 30 species, spatial_full random level, 2 latent factors, probit)",
    "frozen sweep budget (transient=5000, thin=10, samples=1000, 4 chains)",
    "tracked-block list (Beta, Eta, Lambda, Alpha; Sigma excluded per the disposable gate's finding)",
    "frozen decision rule and its thresholds (3.0x target-block margin, 200.0 no-target ESS floor)"
  ],
  "retired_and_forbidden": {
    "generative_iid_v2": [511000001, 515000324],
    "neural_transport_hmsc_v0_1": [711000001, 719900002],
    "neural_hmsc_importance_sampling_v0_1": [810000001, 813100108],
    "neural_hmsc_flow_transport_v0_1": [820000001, 823100108],
    "reason": "sealed by other protocols and never reusable by this one"
  },
  "freshness_check": {
    "new_ranges_checked": [[830000004, 830000008], [830100017, 830100032]],
    "all_absent_before_this_amendment": true,
    "replacement_after_opening_forbidden": true,
    "cross_role_reuse_forbidden": true
  }
}
