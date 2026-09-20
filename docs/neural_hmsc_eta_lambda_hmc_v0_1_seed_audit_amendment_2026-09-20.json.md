{
  "amendment_date": "2026-09-20",
  "amends": "docs/neural_hmsc_eta_lambda_hmc_v0_1_seed_audit_2026-09-19.json.md",
  "base_commit": "76e0dd6",
  "branch": "feature/neural-transport-hmsc",
  "protocol": "neural_hmsc_eta_lambda_hmc_v0_1",
  "reason": "The original audit's gold_standard_reference_reuse entry claimed job 22087332's chains (dataset seed 501, non-ledger) could serve directly as this protocol's Fixed Validation gold-standard reference for its 27 fixed_validation_contexts, avoiding fresh generation. Re-reading docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_fixed_validation_plan_2026-09-14.md while preparing to implement Fixed Validation found this was a misreading: that run was step 2 of the predecessor's own staged plan, a budget-calibration exercise on ONE representative non-ledger dataset (seed 501) to determine how many sweeps (360000) give gold-standard-quality convergence at this model scope -- not the actual 27-context reference panel. The predecessor's own real 840400M/840500M/840800M blocks were never opened (it closed at the M-H acceptance-calibration stage, before Fixed Validation began), so no 27-context gold-standard data exists anywhere to reuse. What IS legitimately reusable is the calibrated BUDGET (360000 sweeps/chain, 8 chains) -- the escalation methodology itself does not need re-running, since the frozen model scope is unchanged -- but each of this protocol's own 27 fixed_validation_contexts still needs its own fresh gold-standard reference chains generated at that budget. This amendment corrects the record and reserves the seeds that step actually requires; it does not claim job 22087332's data as this protocol's reference data going forward, and does not change the frozen model scope, the 27-context panel size, or any other block already reserved.",
  "decision": "correct_gold_standard_reuse_claim_and_reserve_missing_block",
  "ledger_search_roots": [
    "docs",
    "examples",
    "tests",
    "pyhmsc",
    "hmsc"
  ],
  "corrected_gold_standard_reference_note": {
    "what_is_reused": "the calibrated sweep budget only (360000 sweeps/chain, established via job 22087332's escalation study at this exact frozen model scope) -- not any actual chain data.",
    "what_is_not_reused": "job 22087332's own chains (dataset seed 501, non-ledger) are NOT this protocol's gold-standard reference for any of its 27 fixed_validation_contexts. They remain what they always were: a one-off, non-ledger budget-calibration run belonging to the predecessor protocol's own staged plan.",
    "what_this_protocol_still_needs": "fresh gold-standard reference chains (classical-Gibbs-only, 360000 sweeps/chain, 8 chains) for each of its own 27 fixed_validation_contexts (850200001-850200027) -- real, uncached compute, sized below."
  },
  "additional_blocks": {
    "fixed_validation_gold_standard_chain_seeds": {
      "range": [850700001, 850700216],
      "count": 216,
      "opened": false,
      "note": "27 contexts x 8 chains, classical-Gibbs-only (no HMC move, no candidate involvement), 360000 sweeps/chain -- the actual gold-standard reference this protocol's Fixed Validation parity gates compare the candidate against, generated fresh per context rather than reused from any other protocol's run."
    }
  },
  "role_rules_addendum": {
    "fixed_validation_gold_standard_chain_seeds": "classical_gibbs-only long reference chains for parity scoring; no candidate (HMC) involvement, no neural component, no training"
  },
  "unchanged_from_original_preregistration": [
    "frozen model scope (100 sites, 30 species, spatial_full random level, nf=4, probit)",
    "27-context fixed_validation panel size",
    "fixed_validation_contexts (850200001-850200027) and fixed_validation_teacher_chain_seeds (850300001-850300216, the candidate's own 8 chains/context) unchanged",
    "reserved_evaluation and hmc_momentum_sampling_seeds blocks unchanged",
    "no seed opened by this amendment -- all_reserved_blocks_opened remains false"
  ],
  "freshness_check": {
    "new_ranges_checked": [[850700001, 850700216]],
    "all_absent_before_this_amendment": true,
    "replacement_after_opening_forbidden": true,
    "cross_role_reuse_forbidden": true
  }
}
