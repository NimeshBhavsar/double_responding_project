"""
application.py
================

Applies a trained amortizer (from bayesflow_setup.build_workflow /
train_model) to a real (or, for now, placeholder) participant dataset, and
reproduces the paper's own diagnostic plot style: defective CDFs of RT for
correct/error initial responses, with double-response proportions plotted
at x=0 (Fig. 2 of Evans et al., 2020).

Everything here again goes through the generic `posterior_sampler(x, n)`
interface from validation.py, so it works identically whether `x` is a
placeholder simulated dataset or real CSV data, and whether the sampler
wraps a trained BayesFlow network or (for pipeline testing) the dummy
stub.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from simulators import SIMULATORS, PARAM_NAMES, SimConfig
from bayesflow_setup import trials_to_array


def df_to_trial_array(df: pd.DataFrame, n_trials_fixed: int, rng=None) -> np.ndarray:
    """Same fixed-size (n_trials, 4) representation used in training,
    built here from a real/placeholder pandas DataFrame instead of a
    simulator output dict."""
    rng = rng or np.random.default_rng()
    sim_out = {
        "rt": df["rt"].to_numpy(),
        "choice": df["choice"].to_numpy(),
        "correct": df["correct"].to_numpy(),
        "dr": df["dr"].to_numpy(),
        "drt": df["drt"].to_numpy(),
    }
    return trials_to_array(sim_out, n_trials_fixed, rng)


def fit_participant(model: str, df: pd.DataFrame, posterior_sampler,
                     n_trials_fixed: int = None, n_posterior_samples: int = 1000,
                     rng=None) -> dict:
    """
    Runs the amortized posterior on one participant's data.
    Returns posterior samples plus summary (mean, SD, 95% CI) per parameter.
    """
    rng = rng or np.random.default_rng()
    n_trials_fixed = n_trials_fixed or len(df)
    x = df_to_trial_array(df, n_trials_fixed, rng)
    samples = posterior_sampler(x, n_posterior_samples)
    names = PARAM_NAMES[model]
    summary = pd.DataFrame({
        "parameter": names,
        "mean": samples.mean(axis=0),
        "sd": samples.std(axis=0),
        "ci_lo": np.percentile(samples, 2.5, axis=0),
        "ci_hi": np.percentile(samples, 97.5, axis=0),
    })
    return {"samples": samples, "summary": summary, "names": names}


def posterior_predictive_cdf_plot(model: str, df: pd.DataFrame, fit_result: dict,
                                   n_ppc_draws: int = 30, n_sim_trials: int = 20000,
                                   cfg: SimConfig = SimConfig(), rng=None,
                                   participant_label: str = "", savepath=None):
    """
    Reproduces Fig. 2-style defective CDF plots: empirical RT quantiles for
    correct (green) / error (red) initial responses as dots, model-
    predicted quantiles (from posterior-predictive simulation) as
    lines+crosses, and double-response proportions plotted at x=0.

    Posterior predictive simulation: draw `n_ppc_draws` parameter vectors
    from the (already-obtained) posterior samples, simulate a large dataset
    from each, and pool -- this propagates posterior uncertainty into the
    predictive distribution, which is the statistically correct way to do
    a PPC (rather than plugging in the posterior mean only).
    """
    rng = rng or np.random.default_rng()
    sim_fn = SIMULATORS[model]
    samples = fit_result["samples"]
    idx = rng.choice(samples.shape[0], size=min(n_ppc_draws, samples.shape[0]), replace=False)

    pooled = {"rt": [], "correct": [], "dr": [], "drt": []}
    for i in idx:
        out = sim_fn(samples[i], n_sim_trials // len(idx), cfg=cfg, rng=rng)
        for k in pooled:
            pooled[k].append(out[k])
    pooled = {k: np.concatenate(v) for k, v in pooled.items()}

    fig, ax = plt.subplots(figsize=(6, 5))
    quantiles = np.array([.1, .3, .5, .7, .9])

    def defective_cdf(rt, mask, p_total):
        """quantile RTs and their defective (scaled by response proportion) y-values"""
        if mask.sum() == 0:
            return np.array([]), np.array([])
        q_rt = np.quantile(rt[mask], quantiles)
        q_y = quantiles * p_total
        return q_rt, q_y

    # Empirical
    is_err_emp = df["correct"] == 0
    p_cor_emp, p_err_emp = (~is_err_emp).mean(), is_err_emp.mean()
    rt_emp = df["rt"].to_numpy()
    q_cor_x, q_cor_y = defective_cdf(rt_emp, ~is_err_emp.to_numpy(), p_cor_emp)
    q_err_x, q_err_y = defective_cdf(rt_emp, is_err_emp.to_numpy(), p_err_emp)
    ax.plot(q_cor_x, q_cor_y, "go", ms=6, label="empirical correct")
    ax.plot(q_err_x, q_err_y, "ro", ms=6, label="empirical error")
    # Empirical DR proportions at x=0
    ax.plot(0, df.loc[~is_err_emp, "dr"].mean() if (~is_err_emp).any() else 0, "gs", ms=8)
    ax.plot(0, df.loc[is_err_emp, "dr"].mean() if is_err_emp.any() else 0, "rs", ms=8)

    # Model-predicted (posterior predictive)
    is_err_pred = pooled["correct"] == 0
    p_cor_pred, p_err_pred = (~is_err_pred).mean(), is_err_pred.mean()
    q_cor_x2, q_cor_y2 = defective_cdf(pooled["rt"], ~is_err_pred, p_cor_pred)
    q_err_x2, q_err_y2 = defective_cdf(pooled["rt"], is_err_pred, p_err_pred)
    ax.plot(q_cor_x2, q_cor_y2, "g-x", ms=6, label="predicted correct")
    ax.plot(q_err_x2, q_err_y2, "r-x", ms=6, label="predicted error")
    ax.plot(0, pooled["dr"][~is_err_pred].mean() if (~is_err_pred).any() else 0, "g^", ms=8)
    ax.plot(0, pooled["dr"][is_err_pred].mean() if is_err_pred.any() else 0, "r^", ms=8)

    ax.set_xlabel("Response Time (s)")
    ax.set_ylabel("Response Proportion")
    ax.set_title(f"{model}: posterior predictive CDF {participant_label}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)
    return fig, pooled
