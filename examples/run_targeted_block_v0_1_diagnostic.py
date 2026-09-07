"""Milestone 0 diagnostic for `neural_hmsc_targeted_block_v0_1` (re-run at
8 datasets).

The first run (3 datasets, `docs/neural_hmsc_targeted_block_v0_1_diagnostic_result_2026-09-07.md`)
returned `ambiguous_finding`: `Lambda` and `Eta` tied within `1.08x`, short
of the frozen `3.0x` separation margin, though both were severely and
consistently worse than `Beta`/`Alpha` in every dataset. Per the
preregistration's own Frozen Decision Rule section, an ambiguous finding
prescribes re-running with more datasets before any Milestone 1 decision.
This re-run opens the additional seeds reserved in
`docs/neural_hmsc_targeted_block_v0_1_seed_audit_amendment_2026-09-07.json.md`
to bring the total to 8 datasets, re-applying the exact same frozen
procedure and decision rule -- nothing else has changed (same model scope,
same sweep budget, same tracked-block list, same thresholds).

Purely classical: no neural network, no training, no candidate. Measures
per-block bulk ESS/R-hat across `Beta`, `Eta`, `Lambda`, `Alpha` (`Sigma`
dropped -- fixed under this model's probit response, confirmed by the
disposable gate) on 8 independently simulated datasets at the frozen model
scope (100 sites, 30 species, one `spatial_full` random level, 2 latent
factors), each fit with 4 chains at the frozen 15000-sweep budget
(`transient=5000, thin=10, samples=1000`). Applies the frozen decision rule
to the aggregated (worst-case-across-datasets) per-block minimum ESS to
report a target-block finding, a no-target finding, or an ambiguous
finding -- this script makes that classification only; it does not act on
it.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from pyhmsc import HmscModel
from pyhmsc.neural.generative_iid_mcmc import bulk_ess_values, split_rhat_values
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset

N_SITES = 100
N_SPECIES = 30
N_FACTORS = 2

# 8 total: the original 3 (830000001-830000003 / 830100001-830100012) plus
# 5 more reserved by the seed audit amendment (830000004-830000008 /
# 830100013-830100032, contiguous with the original ranges).
FULL_N_DATASETS = 8
DIAGNOSTIC_CONTEXT_SEEDS = list(range(830000001, 830000001 + FULL_N_DATASETS))
DIAGNOSTIC_CHAIN_SEED_BLOCKS = [
    list(range(830100001 + 4 * i, 830100001 + 4 * i + 4)) for i in range(FULL_N_DATASETS)
]

TRANSIENT = 5000
THIN = 10
SAMPLES = 1000
CHAINS = 4

TRACKED_BLOCKS = ["Beta", "Eta", "Lambda", "Alpha"]

TARGET_BLOCK_RATIO = 3.0
NO_TARGET_ESS_FLOOR = 200.0


def _array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _run_one_dataset(context_seed: int, chain_seeds: list[int], workdir: Path) -> dict:
    dataset = simulate_spatial_latent_effect_dataset(
        n_sites=N_SITES,
        n_species=N_SPECIES,
        n_factors=N_FACTORS,
        distribution="probit",
        seed=context_seed,
    )
    finite_inputs = bool(
        np.isfinite(dataset.X.to_numpy()).all()
        and np.isfinite(dataset.Y.to_numpy()).all()
    )
    fingerprint = _array_sha256(dataset.X.to_numpy(), dataset.Y.to_numpy())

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

    per_block_samples: dict[str, list[np.ndarray]] = {name: [] for name in TRACKED_BLOCKS}
    t0 = time.time()
    for chain_index, chain_seed in enumerate(chain_seeds):
        fit = model.sample(
            samples=SAMPLES,
            transient=TRANSIENT,
            thin=THIN,
            chains=1,
            init="python-native",
            verbose=TRANSIENT + SAMPLES * THIN,
            workdir=workdir / f"chain_{chain_index}",
            rng_seed=chain_seed,
        )
        per_block_samples["Beta"].append(fit.beta_samples())
        per_block_samples["Eta"].append(fit.eta_samples())
        per_block_samples["Lambda"].append(fit.lambda_samples())
        per_block_samples["Alpha"].append(fit.alpha_samples())
        print(
            f"  chain {chain_index} (seed {chain_seed}) complete "
            f"({time.time() - t0:.1f}s elapsed so far)",
            flush=True,
        )
    wall_clock_seconds = time.time() - t0

    block_results = {}
    all_finite = finite_inputs
    for name in TRACKED_BLOCKS:
        stacked = np.concatenate(per_block_samples[name], axis=0)  # [chains, draws, ...]
        finite = bool(np.isfinite(stacked).all())
        all_finite = all_finite and finite
        flat = stacked.reshape(stacked.shape[0], stacked.shape[1], -1)
        rhat = split_rhat_values(flat)
        ess = bulk_ess_values(flat)
        block_results[name] = {
            "shape": list(stacked.shape),
            "finite": finite,
            "max_split_rhat": float(np.max(rhat)),
            "min_bulk_ess": float(np.min(ess)),
        }

    return {
        "context_seed": context_seed,
        "chain_seeds": chain_seeds,
        "corpus_fingerprint_sha256": fingerprint,
        "finite_inputs": finite_inputs,
        "wall_clock_seconds": wall_clock_seconds,
        "all_finite": all_finite,
        "blocks": block_results,
    }


def main() -> None:
    workdir_root = Path("/private/tmp/targeted_block_v0_1_diagnostic")
    workdir_root.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "protocol": "neural_hmsc_targeted_block_v0_1",
        "stage": "diagnostic",
        "n_sites": N_SITES,
        "n_species": N_SPECIES,
        "n_factors": N_FACTORS,
        "n_datasets": FULL_N_DATASETS,
        "sweep_budget": {"transient": TRANSIENT, "thin": THIN, "samples": SAMPLES, "chains": CHAINS},
        "tracked_blocks": TRACKED_BLOCKS,
        "datasets": [],
    }

    all_finite = True
    t_start = time.time()
    for index, (context_seed, chain_seeds) in enumerate(
        zip(DIAGNOSTIC_CONTEXT_SEEDS, DIAGNOSTIC_CHAIN_SEED_BLOCKS)
    ):
        print(f"[{index + 1}/{FULL_N_DATASETS}] dataset context_seed={context_seed}", flush=True)
        result = _run_one_dataset(
            context_seed, chain_seeds, workdir_root / f"dataset_{context_seed}"
        )
        report["datasets"].append(result)
        all_finite = all_finite and result["all_finite"]
        print(
            f"[{index + 1}/{FULL_N_DATASETS}] done: finite={result['all_finite']} "
            f"wall_clock={result['wall_clock_seconds']:.1f}s",
            flush=True,
        )

    report["wall_clock_seconds"] = time.time() - t_start
    report["all_disposable_checks_finite"] = all_finite

    # Aggregate: worst-case (min) ESS and worst-case (max) R-hat per block
    # across the 3 datasets, per the Frozen Diagnostic Procedure.
    aggregate = {}
    for name in TRACKED_BLOCKS:
        min_ess_per_dataset = [d["blocks"][name]["min_bulk_ess"] for d in report["datasets"]]
        max_rhat_per_dataset = [d["blocks"][name]["max_split_rhat"] for d in report["datasets"]]
        aggregate[name] = {
            "aggregated_min_ess": float(np.min(min_ess_per_dataset)),
            "aggregated_max_rhat": float(np.max(max_rhat_per_dataset)),
            "min_ess_per_dataset": min_ess_per_dataset,
            "max_rhat_per_dataset": max_rhat_per_dataset,
        }
    report["aggregate"] = aggregate

    # Frozen Decision Rule.
    ordered = sorted(TRACKED_BLOCKS, key=lambda name: aggregate[name]["aggregated_min_ess"])
    worst_block = ordered[0]
    worst_ess = aggregate[worst_block]["aggregated_min_ess"]
    next_ess = aggregate[ordered[1]]["aggregated_min_ess"] if len(ordered) > 1 else None

    if all(aggregate[name]["aggregated_min_ess"] >= NO_TARGET_ESS_FLOOR for name in TRACKED_BLOCKS):
        decision = "no_target_finding"
        decision_detail = (
            f"every tracked block's aggregated minimum ESS is >= {NO_TARGET_ESS_FLOOR}"
        )
    elif next_ess is not None and next_ess > 0 and (next_ess / worst_ess) >= TARGET_BLOCK_RATIO:
        decision = "target_block_finding"
        decision_detail = (
            f"{worst_block} aggregated min ESS ({worst_ess:.1f}) is "
            f"{next_ess / worst_ess:.2f}x lower than the next-lowest block "
            f"({ordered[1]}, {next_ess:.1f})"
        )
    else:
        decision = "ambiguous_finding"
        decision_detail = (
            f"no block clears the {NO_TARGET_ESS_FLOOR} ESS floor with a clean "
            f"{TARGET_BLOCK_RATIO}x margin over the next-lowest block"
        )

    report["decision"] = decision
    report["decision_detail"] = decision_detail
    report["decision_ranking_low_to_high_ess"] = [
        {"block": name, "aggregated_min_ess": aggregate[name]["aggregated_min_ess"]}
        for name in ordered
    ]
    report["explicit_non_claims"] = (
        "This is Milestone 0 only: a classical diagnostic. It authorizes no "
        "Milestone 1 implementation regardless of decision. A target_block_finding "
        "licenses -- does not guarantee -- a future Milestone 1 preregistration "
        "targeting that block specifically."
    )

    report_path = Path("docs/neural_hmsc_targeted_block_v0_1_diagnostic_rerun_2026-09-07.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"\nwrote {report_path}")


if __name__ == "__main__":
    main()
