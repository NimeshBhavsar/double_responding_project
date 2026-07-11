"""
priors.py
=========

Weakly-informative priors for the three models, on a parameterisation
sensible for RT data measured in seconds. All priors are truncated Normals
(mass restricted to the psychologically plausible region), sampled via
inverse-CDF so we never reject-sample (important for BayesFlow: prior
sampling must be fast and vectorisable since it's called every training
batch).

Parameterisation reminder (see simulators.PARAM_NAMES):
    RDM: v_c, v_e, b, t0, A
    LI : v_c, v_e, b, t0, A, beta
    LCA: v_c, v_e, b, t0, A, beta, lam

Constraint handled explicitly: starting-point range A must stay below
threshold b (otherwise trials start "pre-crossed"). We sample A as a
fraction of b (A = frac * b, frac ~ Uniform(0, 0.9)) rather than sampling A
and b independently and rejecting -- this keeps the prior a genuine joint
distribution with a simple, fast, differentiable-free sampler, which matters
for simulation-based training throughput.

FLAG: the paper fits these models with much more flexible priors implicitly
defined via DE-MCMC starting ranges; because we need proper *generative*
priors for BayesFlow (not just an optimiser initial range), we had to commit
to explicit distributions here. These should be sanity-checked against the
empirical scale of the data before running real applications (Section
"Validation / prior predictive check" in the main notebook).
"""

from __future__ import annotations
import numpy as np
from scipy.stats import truncnorm


def _tnorm(rng, mean, sd, lower, upper, size):
    a, b = (lower - mean) / sd, (upper - mean) / sd
    return truncnorm.rvs(a, b, loc=mean, scale=sd, size=size, random_state=rng)


def sample_prior(model: str, batch_size: int, rng: np.random.Generator = None) -> np.ndarray:
    """
    Returns an array of shape (batch_size, n_params) with columns matching
    simulators.PARAM_NAMES[model].
    """
    rng = rng or np.random.default_rng()

    v_c = _tnorm(rng, mean=2.5, sd=1.0, lower=0.2, upper=8.0, size=batch_size)
    v_e = _tnorm(rng, mean=1.0, sd=0.8, lower=0.0, upper=6.0, size=batch_size)
    b   = _tnorm(rng, mean=1.5, sd=0.5, lower=0.3, upper=4.0, size=batch_size)
    t0  = _tnorm(rng, mean=0.30, sd=0.10, lower=0.05, upper=0.60, size=batch_size)
    frac_A = rng.uniform(low=0.05, high=0.9, size=batch_size)
    A = frac_A * b

    cols = [v_c, v_e, b, t0, A]

    if model in ("LI", "LCA"):
        beta = _tnorm(rng, mean=1.2, sd=0.7, lower=0.0, upper=5.0, size=batch_size)
        cols.append(beta)

    if model == "LCA":
        lam = _tnorm(rng, mean=1.0, sd=0.6, lower=0.0, upper=5.0, size=batch_size)
        cols.append(lam)

    return np.stack(cols, axis=1)


def prior_bounds(model: str) -> dict:
    """Rough (lower, upper) bounds per parameter, used for recovery plots
    and to sanity-check posterior samples fall in a plausible range."""
    bounds = {
        "v_c": (0.0, 8.0), "v_e": (0.0, 6.0), "b": (0.0, 4.5),
        "t0": (0.0, 0.7), "A": (0.0, 4.0),
        "beta": (0.0, 6.0), "lam": (0.0, 6.0),
    }
    from simulators import PARAM_NAMES
    return {p: bounds[p] for p in PARAM_NAMES[model]}
