import os
import json
from contextlib import nullcontext
import time
import argparse
import numpy as np
import tensorflow as tf
from hmsc.gibbs_sampler import GibbsSampler
from hmsc.utils.export_rds_utils import (
    load_model_from_rds,
    save_chains_postList_to_rds,
)
from hmsc.utils.export_json_utils import save_chains_postList_to_json
from hmsc.utils.export_hdf5_utils import save_chains_postList_to_hdf5
from hmsc.utils.export_zarr_utils import save_chains_postList_to_zarr
from hmsc.utils.export_native_utils import load_native_params
from hmsc.utils.import_utils import (
    load_model_dims,
    load_model_data,
    load_prior_hyperparams,
    load_random_level_hyperparams,
    load_model_hyperparams,
    init_params,
)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


def load_params(file_path, dtype=np.float64):
    if os.path.splitext(file_path)[1].lower() == ".json":
        return load_native_params(file_path, dtype)
    hmscImport, hmscModel = load_model_from_rds(file_path)
    modelDims = load_model_dims(hmscModel)
    modelData = load_model_data(hmscModel, hmscImport.get("initParList"), dtype)
    priorHyperparams = load_prior_hyperparams(hmscModel, dtype)
    # currently not used at all
    # modelHyperparams = load_model_hyperparams(hmscModel, hmscImport.get("dataParList"))
    modelHyperparams = None
    rLHyperparams = load_random_level_hyperparams(hmscModel, hmscImport.get("dataParList"), dtype)
    initParList = init_params(hmscImport.get("initParList"), modelData, modelDims, rLHyperparams, dtype)
    nChains = int(hmscImport.get("nChains")[0])
  
    return modelDims, modelData, priorHyperparams, modelHyperparams, rLHyperparams, initParList, nChains


def load_native_metadata(file_path):
    if os.path.splitext(file_path)[1].lower() != ".json":
        return None
    with open(file_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_sampler_supported_params(rLHyperparams):
    """Fail early for native artifacts that compile but are not sampler-ready."""
    unsupported = []
    for idx, params in enumerate(rLHyperparams):
        if int(params.get("xDim", 0)) > 0 and int(params.get("sDim", 0)) > 0:
            spatial_method = params.get("spatialMethod")
            if spatial_method not in {"Full", "GPP", "NNGP"}:
                unsupported.append(
                    f"random level {idx} combines xDim={int(params['xDim'])} with "
                    f"{spatial_method} spatial random slopes"
                )
    if unsupported:
        raise NotImplementedError(
            "Native random-slope sampling currently supports iid and spatial random levels: "
            + ", ".join(unsupported)
        )


def has_random_slopes(rLHyperparams):
    return any(int(params.get("xDim", 0)) > 0 for params in rLHyperparams)


def validate_lie_jump_supported_params(rLHyperparams):
    """Fail early (eagerly, before tracing) if Lie-Jump is requested but no
    random level in the model is eligible for it, or an eligible level has
    an nfMin that would allow nf==0 (which the scaling arm's cycling
    schedule, floormod(n, nf), cannot handle). Eligible levels are silently
    skipped (not an error) if the move is simply not applicable to them --
    this only fires if the feature as a whole would be a silent no-op, or
    would hit an otherwise-unguarded zero-factor edge case.
    """
    eligible = [
        idx for idx, params in enumerate(rLHyperparams)
        if float(params.get("sDim", 0)) > 0
        and params.get("spatialMethod") == "Full"
        and int(params.get("xDim", 0)) == 0
    ]
    if not eligible:
        raise ValueError(
            "lie_jump_thin > 0 was requested but no random level is eligible "
            "(requires sDim>0, spatialMethod=='Full', xDim==0); it would be a silent no-op"
        )
    bad_nfmin = [idx for idx in eligible if int(rLHyperparams[idx].get("nfMin", 1)) < 1]
    if bad_nfmin:
        raise ValueError(
            "lie_jump_thin > 0 requires nfMin >= 1 on every eligible random level; "
            f"levels {bad_nfmin} have nfMin < 1"
        )


def validate_intercept_sweep_supported_params(rLHyperparams, modelDims, initParList):
    """Fail early (eagerly, before tracing) if Intercept-Sweep is requested
    but no random level in the model is eligible, the model uses BetaSel
    covariate selection (ncsel>0 -- the intercept covariate group could be
    masked out for some species, silently breaking the move's invariance
    with no error or NaN; this has never been validated and is rejected
    outright rather than partially supported), or X's column 0 is not a
    genuine all-ones intercept column (the move's whole derivation depends
    on this; some x_formula strings, e.g. ending in "- 1" or "+ 0", legally
    compile intercept-free models).
    """
    eligible = [
        idx for idx, params in enumerate(rLHyperparams)
        if float(params.get("sDim", 0)) > 0
        and params.get("spatialMethod") == "Full"
        and int(params.get("xDim", 0)) == 0
    ]
    if not eligible:
        raise ValueError(
            "intercept_sweep_thin > 0 was requested but no random level is eligible "
            "(requires sDim>0, spatialMethod=='Full', xDim==0); it would be a silent no-op"
        )
    if int(modelDims.get("ncsel", 0)) > 0:
        raise ValueError(
            "intercept_sweep_thin > 0 is not supported for models with BetaSel covariate "
            "selection (ncsel>0) -- the intercept covariate group could be masked for some "
            "species, silently breaking the move's invariance; this has not been validated"
        )
    Xeff0 = np.asarray(initParList[0]["Xeff"])
    if Xeff0.ndim != 2:
        raise ValueError(
            "intercept_sweep_thin > 0 requires a 2-D Xeff (no per-species design matrix); "
            f"got ndim={Xeff0.ndim}"
        )
    if not np.allclose(Xeff0[:, 0], 1.0):
        raise ValueError(
            "intercept_sweep_thin > 0 requires X's column 0 to be a genuine all-ones "
            "intercept column -- this model's x_formula appears to omit the intercept"
        )


def run_gibbs_sampler(
    num_samples,
    sample_thining,
    sample_burnin,
    verbose,
    init_obj_file_path,
    postList_file_path,
    chainIndList=None,
    rng_seed=0,
    hmc_leapfrog_steps=10,
    hmc_thin=10,
    lie_jump_thin=0,
    intercept_sweep_thin=0,
    flag_update_beta_eta=True,
    truncated_normal_library="tf",
    flag_save_eta=True,
    flag_profile=False,
    dtype=np.float64,
):
    (
        modelDims,
        modelData,
        priorHyperparams,
        modelHyperparams, #this precomputed one (e.g. Qg) is currently not used and is computed at runtime
        rLHyperparams,
        initParList,
        nChainsTotal,
    ) = load_params(init_obj_file_path, dtype)
    if os.path.splitext(init_obj_file_path)[1].lower() == ".json":
        validate_sampler_supported_params(rLHyperparams)
    if lie_jump_thin > 0:
        validate_lie_jump_supported_params(rLHyperparams)
    if intercept_sweep_thin > 0:
        validate_intercept_sweep_supported_params(rLHyperparams, modelDims, initParList)
    if has_random_slopes(rLHyperparams):
        if hmc_thin > 0:
            raise NotImplementedError("HMC updates are not enabled for native random-slope models")
        if flag_update_beta_eta:
            print("Disabling updateBetaEta for native random-slope model")
            flag_update_beta_eta = False
    gibbs = GibbsSampler(modelDims, modelData, priorHyperparams, rLHyperparams)
    
    if chainIndList is None:
      chainIndList = [*range(nChainsTotal)]
    else:
      chainIndListNew = [chainInd for chainInd in chainIndList if chainInd < nChainsTotal]
      if chainIndList != chainIndListNew:
        print("Input chainIndList", chainIndList)
        print("Adjusted chainIndList", chainIndListNew)
        chainIndList = chainIndListNew

    print("Initializing TF graph")
    # print("outside seed %d" % (rng_seed+42))
    # tf.keras.utils.set_random_seed(rng_seed+42)
    # tf.config.experimental.enable_op_determinism()
    # tf.print("outside tf.function:", tf.random.normal([1]))
    startTime = time.time()
    parSamples = gibbs.sampling_routine(
        initParList[0],
        num_samples=tf.constant(1),
        sample_burnin=tf.constant(1),
        sample_thining=tf.constant(1),
        verbose=verbose,
        hmc_leapfrog_steps=hmc_leapfrog_steps,
        hmc_thin=hmc_thin,
        lie_jump_thin=lie_jump_thin,
        intercept_sweep_thin=intercept_sweep_thin,
        flag_update_beta_eta=flag_update_beta_eta,
        truncated_normal_library=truncated_normal_library,
        flag_save_eta=flag_save_eta,
        # rng_seed=(rng_seed+42),
        dtype=dtype,
    )
    elapsedTime = time.time() - startTime
    print("TF graph initialized in %.1f sec" % elapsedTime)
     
    print("Running TF Gibbs sampler for %d chains with indices" % len(chainIndList), chainIndList)
    with tf.profiler.experimental.Profile('logdir') if flag_profile else nullcontext():
        startTime = time.time()
        postList = [None] * len(chainIndList)
        
        for chainInd, chain in enumerate(chainIndList):
            print("\n", "Computing chain %d" % chain)
            # print("outside seed %d" % (rng_seed + chain))
            # tf.keras.utils.set_random_seed(rng_seed + chain)
            # tf.print("outside tf.function:", tf.random.normal([1]))
    
            parSamples = gibbs.sampling_routine(
                initParList[chain],
                num_samples=tf.constant(num_samples),
                sample_burnin=tf.constant(sample_burnin),
                sample_thining=tf.constant(sample_thining),
                verbose=verbose,
                hmc_leapfrog_steps=hmc_leapfrog_steps,
                hmc_thin=hmc_thin,
                lie_jump_thin=lie_jump_thin,
                intercept_sweep_thin=intercept_sweep_thin,
                flag_update_beta_eta=flag_update_beta_eta,
                truncated_normal_library=truncated_normal_library,
                flag_save_eta=flag_save_eta,
                # rng_seed=(rng_seed+chain),
                dtype=dtype,
            )
            postList[chainInd] = [None] * num_samples
            for n in range(num_samples):
                parSnapshot = {
                    "Beta": parSamples["Beta"][n],
                    "BetaSel": [samples[n] for samples in parSamples["BetaSel"]],
                    "Gamma": parSamples["Gamma"][n],
                    "iV": parSamples["iV"][n],
                    "rhoInd": parSamples["rhoInd"][n],
                    "sigma": parSamples["sigma"][n],
                    "Lambda": [samples[n] for samples in parSamples["Lambda"]],
                    "Psi": [samples[n] for samples in parSamples["Psi"]],
                    "Delta": [samples[n] for samples in parSamples["Delta"]],
                    "Eta": [samples[n] for samples in parSamples["Eta"]] if flag_save_eta else None,
                    "AlphaInd": [samples[n] for samples in parSamples["AlphaInd"]],
                    "wRRR": parSamples["wRRR"][n] if "wRRR" in parSamples else None,
                    "PsiRRR": parSamples["PsiRRR"][n] if "PsiRRR" in parSamples else None,
                    "DeltaRRR": parSamples["DeltaRRR"][n] if "DeltaRRR" in parSamples else None,
                }
                postList[chainInd][n] = parSnapshot
            
            elapsedTime = time.time() - startTime
            print("\n", "%d chains completed in %.1f sec" % (chainInd+1, elapsedTime))
    
        elapsedTime = time.time() - startTime
        print("\n", "Whole Gibbs sampler elapsed %.1f" % elapsedTime)
    
    output_suffix = os.path.splitext(postList_file_path)[1].lower()
    metadata = load_native_metadata(init_obj_file_path)
    if output_suffix == ".json":
        save_chains_postList_to_json(postList, postList_file_path, len(chainIndList))
    elif output_suffix in {".h5", ".hdf5"}:
        save_chains_postList_to_hdf5(
            postList,
            postList_file_path,
            len(chainIndList),
            elapsedTime,
            flag_save_eta,
            metadata=metadata,
        )
    elif output_suffix == ".zarr":
        save_chains_postList_to_zarr(
            postList,
            postList_file_path,
            len(chainIndList),
            elapsedTime,
            flag_save_eta,
            metadata=metadata,
        )
    else:
        save_chains_postList_to_rds(postList, postList_file_path, len(chainIndList), elapsedTime, flag_save_eta)


if __name__ == "__main__":

    argParser = argparse.ArgumentParser()
    argParser.add_argument(
        "-s",
        "--samples",
        type=int,
        default=2,
        help="number of samples obtained per chain",
    )
    argParser.add_argument(
        "-b",
        "--transient",
        type=int,
        default=0,
        help="number of samples discarded before recording posterior samples",
    )
    argParser.add_argument(
        "-t",
        "--thin",
        type=int,
        default=1,
        help="number of samples between each recording of posterior samples",
    )
    argParser.add_argument(
        "-c",
        "--chains",
        type=int,
        nargs='+',
        default=None,
        help="indices of chains to fit",
    )
    argParser.add_argument(
        "-i",
        "--input",
        type=str,
        default="TF-init-obj.rds",
        help="input RDS file with parameters for model initialization",
    )
    argParser.add_argument(
        "-o",
        "--output",
        type=str,
        default="TF-postList-obj.rds",
        help="output RDS file with recorded posterier samples",
    )
    argParser.add_argument(
        "-v",
        "--verbose",
        type=int,
        default=1,
        help="print out information meassages and progress status",
    )
    argParser.add_argument(
        "--hmcleapfrog",
        type=int,
        default=10,
        help="number of leapfrog integrations steps in HMC conditional updater",
    )
    argParser.add_argument(
        "--hmcthin",
        type=int,
        default=0,
        help="number of iterations between HMC conditional updater calls, zero will disable HMC",
    )
    argParser.add_argument(
        "--liejump",
        type=int,
        default=0,
        help="number of iterations between Lie-Jump composite-move calls, zero will disable it "
             "(only applies to random levels with sDim>0, spatialMethod=='Full', xDim==0)",
    )
    argParser.add_argument(
        "--interceptsweep",
        type=int,
        default=0,
        help="number of iterations between Intercept-Sweep Gibbs move calls, zero will disable it "
             "(only applies to random levels with sDim>0, spatialMethod=='Full', xDim==0; "
             "requires ncsel==0 and a genuine all-ones intercept column in X)",
    )
    argParser.add_argument(
        "--updbe",
        type=int,
        default=0,
        help="whether to update Beta and Eta jointly (one random level at a time)",
    )
    argParser.add_argument(
        "--tnlib",
        type=str,
        default="tf",
        choices=["scipy", "tf", "tfd"],
        help="which library is used for sampling trunacted normal: scipy, tf or tfd",
    )
    argParser.add_argument(
        "--fse",
        type=int,
        default=1,
        help="whether to save Eta posterior",
    )
    argParser.add_argument(
        "--profile",
        type=int,
        default=0,
        help="whether to run profiler alongside sampling",
    )
    argParser.add_argument(
        "--rngseed",
        type=int,
        default=0,
        help="random number generator initialization seed",
    )
    argParser.add_argument(
        "--fp",
        type=int,
        default=64,
        choices=[32, 64],
        help="which precision mode is used for sampling: fp32 or fp64",
    )
    argParser.add_argument(
        "--eager",
        type=int,
        default=0,
        choices=[0, 1],
        help="whether to run in eager execution mode"
    )

    args = argParser.parse_args()
    print("args=%s" % args, flush=True)
    print("working directory", os.getcwd(), flush=True)
    init_obj_file_path = args.input
    postList_file_path = args.output
    if args.eager:
      tf.config.run_functions_eagerly(args.eager)
      print("executing Hmsc-HPC eagerly, switch to graph execution for optimal performance", flush=True) 

    dtype = np.float32 if args.fp == 32 else np.float64

    run_gibbs_sampler(
        num_samples=args.samples,
        sample_thining=args.thin,
        sample_burnin=args.transient,
        verbose=args.verbose,
        init_obj_file_path=init_obj_file_path,
        postList_file_path=postList_file_path,
        chainIndList=args.chains,
        rng_seed=args.rngseed,
        hmc_leapfrog_steps=args.hmcleapfrog,
        hmc_thin=args.hmcthin,
        lie_jump_thin=args.liejump,
        intercept_sweep_thin=args.interceptsweep,
        flag_update_beta_eta=bool(args.updbe),
        truncated_normal_library=args.tnlib,
        flag_save_eta=bool(args.fse),
        flag_profile=bool(args.profile),
        dtype=dtype,
    )

print("done")
