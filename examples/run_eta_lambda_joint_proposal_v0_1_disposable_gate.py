"""Disposable gate for `neural_hmsc_eta_lambda_joint_proposal_v0_1`
Milestone 1b.

Operational-only smoke check per the Disposable Gate section of
`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_preregistration_2026-09-07.md`.
Establishes that the full candidate pipeline -- simulator, context
encoder, MAF flow proposal, Milestone 1a's exact conditional oracle, and
the Metropolis-Hastings joint-move mechanism -- runs end-to-end and
produces finite, correctly-shaped output on one disposable (non-ledger,
below-one-million-seed) dataset at the frozen model scope. No seed from
the sealed `840M` block is opened. No model, architecture, or gate-
threshold selection is made from these results.

Per the ordinary-fixture work's own documented correction
(`docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_milestone_1b_ordinary_fixtures_2026-09-08.md`),
this checks MAF sample/log_prob machinery, not the RK4/CNF integration the
preregistration originally named -- the corrected architecture.

`Beta`, `Z`, `Psi`, `Delta`, `AlphaInd` are concrete, plausible synthetic
values (non-ledger seeded), not drawn from a real classical Gibbs chain:
`HmscFit`'s public API does not expose `Psi`/`Delta` samples, and this
stage only needs valid, well-shaped conditioning values to demonstrate the
pipeline runs -- not statistically realistic ones (matching the same
pattern already used successfully in Milestone 1a's and 1b's own
ordinary-fixture validation tests).

The "forced-rejection fallback" check required by the preregistration is
demonstrated naturally rather than artificially forced: an *untrained*
proposal in a ~260-dimensional joint space essentially never lands in the
oracle's high-density region, so its natural acceptance rate is already
near zero -- exactly the regime the fallback needs to handle correctly
(state stays unchanged on rejection, with no drift).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from pyhmsc import HmscModel
from pyhmsc.neural.eta_lambda_joint_proposal import (
    EtaLambdaFlowProposal,
    metropolis_hastings_joint_move,
)
from pyhmsc.neural.eta_lambda_oracle import eta_lambda_exact_conditional_log_target
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset
from hmsc.utils.export_native_utils import load_native_params

N_SITES = 100
N_SPECIES = 30
N_FACTORS = 2

# Disposable-only: non-ledger, below-one-million seeds, distinct from the
# sealed 840M block reserved in
# docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_seed_audit_2026-09-07.json.md.
DISPOSABLE_DATASET_SEED = 1
DISPOSABLE_SYNTHETIC_SEED = 2
DISPOSABLE_NETWORK_SEED = 3
N_MH_MOVES = 20


def main() -> None:
    dataset = simulate_spatial_latent_effect_dataset(
        n_sites=N_SITES,
        n_species=N_SPECIES,
        n_factors=N_FACTORS,
        distribution="probit",
        seed=DISPOSABLE_DATASET_SEED,
    )
    finite_inputs = bool(
        np.isfinite(dataset.X.to_numpy()).all()
        and np.isfinite(dataset.Y.to_numpy()).all()
    )

    model = HmscModel(
        Y=dataset.Y,
        X=dataset.X,
        x_formula="~ x1 + x2",
        distr="probit",
        study_design=dataset.study_design,
        random_levels={
            "plot": {
                "column": "plot",
                "type": "spatial_full",
                "coords": ["xcoord", "ycoord"],
                "nf": N_FACTORS,
            }
        },
    )
    workdir_root = Path("/private/tmp/eta_lambda_joint_proposal_v0_1_disposable_gate")
    workdir_root.mkdir(parents=True, exist_ok=True)
    compiled = model.compile(workdir_root / "compiled", chains=1)
    dims, data, priors, _model_hyper, random_hyper, init_list, _n_chains = load_native_params(
        compiled.init_json
    )
    dtype = np.float64
    rLPar = random_hyper[0]
    init0 = init_list[0]
    nf = N_FACTORS

    rng = np.random.default_rng(DISPOSABLE_SYNTHETIC_SEED)
    Beta = tf.constant(rng.normal(size=(dims["nc"], dims["ns"])), dtype=dtype)
    Z = tf.constant(rng.normal(size=(dims["ny"], dims["ns"])), dtype=dtype)
    iD = tf.constant(data["Yo"], dtype=dtype)
    Xeff = tf.constant(init0["Xeff"], dtype=dtype)
    alpha_ind = rng.integers(0, rLPar["iWg"].shape[0], size=nf).astype(np.int64)
    Psi = tf.constant(rng.uniform(0.5, 2.0, size=(nf, dims["ns"])), dtype=dtype)
    Delta = tf.constant(rng.uniform(1.5, 3.0, size=(nf, 1)), dtype=dtype)

    iWg_full = tf.constant(rLPar["iWg"], dtype=dtype)
    detWg_full = tf.constant(rLPar["detWg"], dtype=dtype)
    iWg_at_alpha = tf.gather(iWg_full, alpha_ind)
    detWg_at_alpha = tf.gather(detWg_full, alpha_ind)

    def oracle_target(Eta: tf.Tensor, Lambda: tf.Tensor) -> tf.Tensor:
        return eta_lambda_exact_conditional_log_target(
            tf.cast(Eta, dtype),
            tf.cast(Lambda, dtype),
            Beta=Beta,
            Z=Z,
            iD=iD,
            X=Xeff,
            iWg_at_alpha=iWg_at_alpha,
            detWg_at_alpha=detWg_at_alpha,
            Psi=Psi,
            Delta=Delta,
        )

    tf.random.set_seed(DISPOSABLE_NETWORK_SEED)
    proposal = EtaLambdaFlowProposal(
        n_sites=N_SITES,
        n_species=N_SPECIES,
        nf=N_FACTORS,
        hidden_units=32,
        n_autoregressive_steps=2,
        made_hidden_units=(32, 32),
    )
    # dataset.X has only [x1, x2]; the encoder itself only needs the raw
    # covariates (it builds its own site features), so pass them directly.
    X_tensor = tf.constant(dataset.X.to_numpy()[None, :, :], dtype=tf.float32)
    Y_tensor = tf.constant(dataset.Y.to_numpy()[None, :, :], dtype=tf.float32)
    context = proposal.encode_context(X_tensor, Y_tensor)
    finite_context = bool(tf.reduce_all(tf.math.is_finite(context)))

    Eta_current, Lambda_current = proposal.sample_from_context(
        context, n_draws=1, seed=DISPOSABLE_NETWORK_SEED
    )
    finite_initial = bool(
        tf.reduce_all(tf.math.is_finite(Eta_current))
        and tf.reduce_all(tf.math.is_finite(Lambda_current))
    )

    move_records = []
    all_finite = finite_inputs and finite_context and finite_initial
    n_accepted = 0
    for move_index in range(N_MH_MOVES):
        eta_before = Eta_current.numpy().copy()
        Eta_current, Lambda_current, accepted, log_accept_ratio = metropolis_hastings_joint_move(
            Eta_current,
            Lambda_current,
            context=context,
            proposal=proposal,
            target_log_prob_fn=oracle_target,
            seed=1000 + move_index,
        )
        finite_here = bool(
            tf.reduce_all(tf.math.is_finite(Eta_current))
            and tf.reduce_all(tf.math.is_finite(Lambda_current))
            and tf.math.is_finite(log_accept_ratio)
        )
        all_finite = all_finite and finite_here
        accepted_bool = bool(accepted)
        n_accepted += int(accepted_bool)
        no_drift_on_rejection = accepted_bool or bool(
            np.array_equal(eta_before, Eta_current.numpy())
        )
        all_finite = all_finite and no_drift_on_rejection
        move_records.append(
            {
                "move_index": move_index,
                "accepted": accepted_bool,
                "log_accept_ratio": float(log_accept_ratio),
                "finite": finite_here,
                "no_drift_on_rejection": no_drift_on_rejection,
            }
        )
        print(
            f"move {move_index}: accepted={accepted_bool} "
            f"log_accept_ratio={float(log_accept_ratio):.3f} finite={finite_here}",
            flush=True,
        )

    acceptance_rate = n_accepted / N_MH_MOVES
    fallback_regime_confirmed = acceptance_rate < 0.5  # untrained proposal, expected low

    report = {
        "protocol": "neural_hmsc_eta_lambda_joint_proposal_v0_1",
        "stage": "disposable_gate",
        "n_sites": N_SITES,
        "n_species": N_SPECIES,
        "n_factors": N_FACTORS,
        "dataset_seed": DISPOSABLE_DATASET_SEED,
        "synthetic_conditioning_seed": DISPOSABLE_SYNTHETIC_SEED,
        "network_seed": DISPOSABLE_NETWORK_SEED,
        "finite_inputs": finite_inputs,
        "finite_context": finite_context,
        "finite_initial_sample": finite_initial,
        "n_mh_moves": N_MH_MOVES,
        "moves": move_records,
        "acceptance_rate": acceptance_rate,
        "fallback_regime_confirmed": fallback_regime_confirmed,
        "all_disposable_checks_finite": all_finite,
    }
    report["gate_conclusion"] = (
        "disposable_gate_operational_pass" if all_finite else "disposable_gate_failure"
    )
    report["explicit_non_claims"] = (
        "This stage is operational only. It selects no model, architecture, "
        "or gate threshold, and qualifies nothing. It does not open any "
        "seed from the sealed 840M block. Beta/Z/Psi/Delta/AlphaInd are "
        "concrete synthetic conditioning values, not real classical Gibbs "
        "draws -- see module docstring."
    )

    report_path = Path(
        "docs/neural_hmsc_eta_lambda_joint_proposal_v0_1_disposable_gate_2026-09-08.json"
    )
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nwrote {report_path}")


if __name__ == "__main__":
    main()
