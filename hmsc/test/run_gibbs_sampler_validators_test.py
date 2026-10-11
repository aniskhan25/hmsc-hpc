import numpy as np
import pytest

from hmsc.run_gibbs_sampler import validate_intercept_sweep_supported_params


def _eligible_rLHyperparams():
    return [{"sDim": 1.0, "spatialMethod": "Full", "xDim": 0}]


def _eligible_init_par_list(n_sites=6, nc=3):
    rng = np.random.default_rng(0)
    Xeff = np.concatenate([np.ones([n_sites, 1]), rng.normal(size=[n_sites, nc - 1])], axis=1)
    return [{"Xeff": Xeff}]


def test_raises_when_no_eligible_level():
    rLHyperparams = [{"sDim": 0, "xDim": 0}]
    with pytest.raises(ValueError, match="no random level is eligible"):
        validate_intercept_sweep_supported_params(
            rLHyperparams, {"ncsel": 0}, _eligible_init_par_list()
        )


def test_raises_when_betasel_active():
    with pytest.raises(ValueError, match="BetaSel"):
        validate_intercept_sweep_supported_params(
            _eligible_rLHyperparams(), {"ncsel": 2}, _eligible_init_par_list()
        )


def test_raises_when_intercept_column_not_all_ones():
    initParList = _eligible_init_par_list()
    initParList[0]["Xeff"][:, 0] = np.array([1.0, 1.0, 1.0, 0.9, 1.0, 1.0])
    with pytest.raises(ValueError, match="all-ones"):
        validate_intercept_sweep_supported_params(
            _eligible_rLHyperparams(), {"ncsel": 0}, initParList
        )


def test_passes_for_valid_eligible_model():
    validate_intercept_sweep_supported_params(
        _eligible_rLHyperparams(), {"ncsel": 0}, _eligible_init_par_list()
    )  # must not raise
