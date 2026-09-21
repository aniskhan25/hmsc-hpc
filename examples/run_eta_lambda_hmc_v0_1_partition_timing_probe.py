"""One-off timing probe for `neural_hmsc_eta_lambda_hmc_v0_1` Fixed
Validation (Task 20 of the current work): measure real per-sweep cost
of `move_mode="hmc"` at the frozen `100`-site/`30`-species/`nf=4` scale
on LUMI, to decide `small` (CPU) vs `small-g` (GPU) before submitting
the real `27`-context candidate run. Not part of the protocol's staged
plan/seed ledger -- uses a non-ledger seed, produces no artifact other
than a timing number, and is not itself a Fixed Validation stage.
"""

from __future__ import annotations

import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pyhmsc import HmscModel
from pyhmsc.neural.eta_lambda_augmented_sampler import run_augmented_gibbs_sampler
from pyhmsc.neural.simulator import simulate_spatial_latent_effect_dataset
from hmsc.utils.export_native_utils import load_native_params

N_SITES = 100
N_SPECIES = 30
SIMULATOR_N_FACTORS = 2
N_FACTORS = 4


def main() -> None:
    import tensorflow as tf
    print("GPUs visible:", tf.config.list_physical_devices("GPU"), flush=True)

    dataset = simulate_spatial_latent_effect_dataset(
        n_sites=N_SITES, n_species=N_SPECIES, n_factors=SIMULATOR_N_FACTORS,
        distribution="probit", seed=850901,
    )
    with TemporaryDirectory() as tmp:
        model = HmscModel(
            Y=dataset.Y, X=dataset.X, x_formula="~ x1 + x2", distr="probit",
            study_design=dataset.study_design,
            random_levels={
                "plot": {
                    "column": "plot", "type": "spatial_full",
                    "coords": ["xcoord", "ycoord"], "nf": N_FACTORS,
                    "nfMin": N_FACTORS, "nfMax": N_FACTORS,
                }
            },
        )
        compiled = model.compile(Path(tmp) / "compiled", chains=1)
        modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains = (
            load_native_params(compiled.init_json)
        )

        t0 = time.time()
        run_augmented_gibbs_sampler(
            initParList[0], modelDims, modelData, priorHyperparams, rLHyperparams,
            num_samples=15, sample_burnin=0, sample_thining=1,
            dtype=np.float64, rng_seed=850902, verbose=0,
        )
        t1 = time.time()
        classical_rate = (t1 - t0) / 15
        print(f"classical_gibbs: {classical_rate:.4f} s/sweep over 15 sweeps", flush=True)

        t0 = time.time()
        samples = run_augmented_gibbs_sampler(
            initParList[0], modelDims, modelData, priorHyperparams, rLHyperparams,
            num_samples=15, sample_burnin=0, sample_thining=1,
            move_mode="hmc", expected_nf=N_FACTORS, on_nf_mismatch="fallback_to_classical",
            num_leapfrog_steps=10, hmc_initial_step_size=0.01, hmc_adaptation_fraction=0.8,
            dtype=np.float64, rng_seed=850903, verbose=0,
        )
        t1 = time.time()
        hmc_rate = (t1 - t0) / 15
        print(f"classical+hmc: {hmc_rate:.4f} s/sweep over 15 sweeps", flush=True)
        print(f"overhead multiple: {hmc_rate / classical_rate:.3f}x", flush=True)
        print("nf_mismatch:", samples["nf_mismatch"], flush=True)
        if samples["nf_mismatch"] is None:
            acc = np.array(samples["hmc_log"]["accepted"])
            print(f"hmc acceptance over these 15 sweeps: {acc.mean():.4f} (n={len(acc)})", flush=True)


if __name__ == "__main__":
    main()
