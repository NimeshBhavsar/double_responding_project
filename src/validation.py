"""
validation.py
==============

Three validation stages, matching the project outline:

  1. Simulator verification  -- prior-predictive qualitative checks against
     the paper's own benchmark phenomena (positive RT skew, rare DRs, more
     DRs after errors, lateral inhibition suppressing over-prediction of
     DRs). We already did a first pass of this in sanity_check.py; here we
     wrap it into reusable, plottable functions.

  2. Parameter recovery -- simulate synthetic "known-truth" datasets from
     the prior, run the trained amortizer's posterior sampler on them, and
     check posterior means correlate with the true generating values.

  3. Calibration (SBC) -- Simulation-Based Calibration (Talts et al., 2018):
     for many prior draws theta*, simulate data, draw L posterior samples,
     compute the rank of theta* among those samples. If the amortizer is
     well-calibrated, ranks should be ~Uniform(0, L). We plot rank
     histograms per parameter.

Design note: to keep this module testable WITHOUT bayesflow installed (this
sandbox has no internet access), every function that needs posterior
samples takes a generic `posterior_sampler(x, n_samples) -> (n_samples, n_params)
array` callable, rather than a bayesflow object directly. `bf_posterior_sampler()`
below is a thin adapter you call once you have a trained workflow.
"""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from simulators import SIMULATORS, PARAM_NAMES, SimConfig
from priors import sample_prior
from bayesflow_setup import trials_to_array


# --------------------------------------------------------------------------
# 1. Simulator verification (prior-predictive qualitative checks)
# --------------------------------------------------------------------------

def prior_predictive_check(model: str, n_draws: int = 20, n_trials: int = 3000,
                            cfg: SimConfig = SimConfig(), rng=None, savepath=None):
    """
    Draws `n_draws` parameter vectors from the prior, simulates `n_trials`
    trials each, and plots (a) RT distributions (should be right-skewed,
    unimodal) and (b) double-response proportions by correct/error status
    (should be small, and larger for errors than corrects -- Table 2/5/6 of
    the paper). This is a qualitative sanity check that the simulator
    produces *paper-like* data before we ever touch real data or spend
    compute training a network on it.
    """
    rng = rng or np.random.default_rng()
    sim_fn = SIMULATORS[model]
    theta = sample_prior(model, n_draws, rng)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    all_p_dr_err, all_p_dr_cor = [], []

    for i in range(n_draws):
        out = sim_fn(theta[i], n_trials, cfg=cfg, rng=rng)
        axes[0].hist(out["rt"], bins=40, histtype="step", alpha=0.5, density=True)
        is_err = out["correct"] == 0
        p_err = out["dr"][is_err].mean() if is_err.sum() > 5 else np.nan
        p_cor = out["dr"][~is_err].mean() if (~is_err).sum() > 5 else np.nan
        all_p_dr_err.append(p_err)
        all_p_dr_cor.append(p_cor)

    axes[0].set_title(f"{model}: prior-predictive RT distributions\n(n={n_draws} prior draws)")
    axes[0].set_xlabel("RT (s)")

    axes[1].boxplot([np.array(all_p_dr_cor)[~np.isnan(all_p_dr_cor)],
                      np.array(all_p_dr_err)[~np.isnan(all_p_dr_err)]],
                     tick_labels=["P(DR | correct)", "P(DR | error)"])
    axes[1].set_title(f"{model}: double-response rate by initial accuracy")
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)
    return fig


# --------------------------------------------------------------------------
# 2. Parameter recovery
# --------------------------------------------------------------------------

def parameter_recovery(model: str, posterior_sampler, n_datasets: int = 100,
                        n_trials: int = 400, n_posterior_samples: int = 500,
                        cfg: SimConfig = SimConfig(), rng=None, savepath=None):
    """
    For `n_datasets` synthetic participants:
        1. draw theta_true ~ prior
        2. simulate a dataset of n_trials trials
        3. get posterior samples from the (trained) amortizer
        4. record posterior mean & 95% CI

    Returns a dict with true values, posterior means, and CIs, and produces
    a scatter plot (true vs. recovered) per parameter with Pearson r
    annotated -- the standard "parameter recovery" plot for SBI/ABC papers.
    """
    rng = rng or np.random.default_rng()
    names = PARAM_NAMES[model]
    n_params = len(names)
    sim_fn = SIMULATORS[model]

    theta_true = sample_prior(model, n_datasets, rng)
    post_means = np.zeros((n_datasets, n_params))
    post_lo = np.zeros((n_datasets, n_params))
    post_hi = np.zeros((n_datasets, n_params))

    for i in range(n_datasets):
        out = sim_fn(theta_true[i], n_trials, cfg=cfg, rng=rng)
        x = trials_to_array(out, n_trials, rng)
        samples = posterior_sampler(x, n_posterior_samples)  # (S, n_params)
        post_means[i] = samples.mean(axis=0)
        post_lo[i] = np.percentile(samples, 2.5, axis=0)
        post_hi[i] = np.percentile(samples, 97.5, axis=0)

    fig, axes = plt.subplots(1, n_params, figsize=(4 * n_params, 4))
    if n_params == 1:
        axes = [axes]
    for j, name in enumerate(names):
        ax = axes[j]
        ax.errorbar(theta_true[:, j], post_means[:, j],
                     yerr=[post_means[:, j] - post_lo[:, j], post_hi[:, j] - post_means[:, j]],
                     fmt="o", alpha=0.4, ms=3, elinewidth=0.5)
        lims = [min(theta_true[:, j].min(), post_means[:, j].min()),
                max(theta_true[:, j].max(), post_means[:, j].max())]
        ax.plot(lims, lims, "k--", lw=1)
        r = np.corrcoef(theta_true[:, j], post_means[:, j])[0, 1]
        rmse = np.sqrt(np.mean((theta_true[:, j] - post_means[:, j]) ** 2))
        ax.set_title(f"{name}\nr={r:.2f}, RMSE={rmse:.2f}")
        ax.set_xlabel("true")
        ax.set_ylabel("posterior mean")
    fig.suptitle(f"{model}: parameter recovery (n={n_datasets} synthetic datasets, "
                 f"{n_trials} trials each)")
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)

    return {"theta_true": theta_true, "post_mean": post_means,
            "post_lo": post_lo, "post_hi": post_hi, "names": names}


# --------------------------------------------------------------------------
# 3. Simulation-Based Calibration (SBC)
# --------------------------------------------------------------------------

def run_sbc(model: str, posterior_sampler, n_datasets: int = 300, n_trials: int = 400,
            n_posterior_samples: int = 100, cfg: SimConfig = SimConfig(), rng=None,
            savepath=None):
    """
    Talts et al. (2018) SBC: rank of theta_true among posterior samples
    should be Uniform(0, n_posterior_samples) if the amortizer's posterior
    is calibrated. Deviations indicate: too-narrow posteriors (U-shaped
    rank histogram, overconfident), too-wide posteriors (hump-shaped,
    underconfident), or systematic bias (skewed histogram).
    """
    rng = rng or np.random.default_rng()
    names = PARAM_NAMES[model]
    n_params = len(names)
    sim_fn = SIMULATORS[model]

    ranks = np.zeros((n_datasets, n_params), dtype=int)

    for i in range(n_datasets):
        theta_i = sample_prior(model, 1, rng)[0]
        out = sim_fn(theta_i, n_trials, cfg=cfg, rng=rng)
        x = trials_to_array(out, n_trials, rng)
        samples = posterior_sampler(x, n_posterior_samples)
        ranks[i] = (samples < theta_i[None, :]).sum(axis=0)

    fig, axes = plt.subplots(1, n_params, figsize=(3.5 * n_params, 3.5))
    if n_params == 1:
        axes = [axes]
    for j, name in enumerate(names):
        axes[j].hist(ranks[:, j], bins=20, range=(0, n_posterior_samples),
                      color="steelblue", edgecolor="white")
        axes[j].axhline(n_datasets / 20, color="k", ls="--", lw=1)
        axes[j].set_title(name)
        axes[j].set_xlabel("rank")
    fig.suptitle(f"{model}: SBC rank histograms (n={n_datasets}); "
                 "flat = well-calibrated")
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)
    return ranks


# --------------------------------------------------------------------------
# Adapters to plug a *real* trained BayesFlow workflow into the generic
# `posterior_sampler(x, n_samples)` interface used above.
# --------------------------------------------------------------------------

def bf_posterior_sampler(workflow, model: str):
    """
    Returns a callable `sampler(x, n_samples)` wrapping a trained BayesFlow
    workflow's `.sample()` method for a single dataset `x` of shape
    (n_trials, TRIAL_DIM). Adjust key names ("trials", parameter names) if
    your installed bayesflow version differs -- see the flag at the top of
    bayesflow_setup.py.
    """
    names = PARAM_NAMES[model]

    def sampler(x: np.ndarray, n_samples: int) -> np.ndarray:
        conditions = {"trials": x[None, ...]}  # add batch dim of size 1
        draws = workflow.approximator.sample(num_samples=n_samples, conditions=conditions)
        # draws expected as dict[param_name] -> (1, n_samples); stack to (n_samples, n_params)
        return np.stack([np.asarray(draws[name]).reshape(-1) for name in names], axis=1)

    return sampler


def dummy_posterior_sampler(model: str, noise_scale: float = 0.15):
    """
    A FAKE posterior sampler (perturbed truth + noise) used ONLY to test
    that the validation plotting code (recovery scatterplots, SBC rank
    histograms) runs correctly before a real BayesFlow network is trained.
    NEVER use this to report actual results -- it is a unit-test stub, not
    a model. Demonstrated in the main notebook so the pipeline can be
    smoke-tested end-to-end without a GPU / bayesflow installation.
    """
    from simulators import PARAM_NAMES as _PN

    def sampler(x: np.ndarray, n_samples: int, _truth_holder={}) -> np.ndarray:
        raise RuntimeError(
            "dummy_posterior_sampler needs the true theta to fake a posterior; "
            "use dummy_posterior_sampler_factory(theta_true) per-dataset instead."
        )
    return sampler


def dummy_posterior_sampler_factory(model: str, theta_true: np.ndarray, noise_scale: float = 0.15,
                                     rng=None):
    """Per-dataset fake sampler: N(theta_true, noise_scale * |theta_true|)."""
    rng = rng or np.random.default_rng()
    n_params = theta_true.shape[0]

    def sampler(x: np.ndarray, n_samples: int) -> np.ndarray:
        sd = np.maximum(noise_scale * np.abs(theta_true), 0.05)
        return rng.normal(loc=theta_true, scale=sd, size=(n_samples, n_params))

    return sampler
