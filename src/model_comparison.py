"""
model_comparison.py
=====================

Compares RDM, LI, and LCA on the four axes listed in the project outline:

  1. Posterior predictive performance -- how well does each model's
     posterior-predictive distribution match the empirical RT quantiles AND
     double-response proportions (a scalar discrepancy score, since eyeballing
     CDF plots doesn't scale to 3 models x many participants x 2 experiments).

  2. Recovery accuracy -- pull the RMSE / correlation numbers already
     computed in validation.parameter_recovery for each model side by side.

  3. Ability to explain double responses specifically -- isolate the DR-
     related terms of the discrepancy score (this is the paper's actual
     headline finding: models differ mainly in the DR proportions, not the
     bulk RT distribution, cf. Section 2.2.2 "the choice response time
     distributions alone were unable to qualitatively distinguish between
     these models").

  4. Computational efficiency -- wall-clock time for (a) training the
     amortizer once and (b) amortized inference per participant, contrasted
     qualitatively against the paper's own PDA+DE-MCMC approach (5 refits x
     50 samples x 10,000-trial simulations per likelihood evaluation, see
     Section 2.1.2) -- this is one of the main *practical* selling points of
     using SBI/BayesFlow for this project rather than re-implementing PDA.

Note: this module does NOT replace formal Bayesian model comparison (e.g.
Bayes factors, WAIC) -- BayesFlow's amortized posteriors don't directly give
you a marginal likelihood. If the group wants a formal model-selection
metric, look into BayesFlow's model-comparison workflow
(`bf.approximators.PosteriorApproximator` sibling classes / amortized model
choice using a bf.networks classifier over simulations from RDM/LI/LCA
jointly) -- flagged here as a possible "further work" paragraph rather than
core scope, since it requires training a 4th network (a classifier) on top
of everything else.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import time
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from simulators import SIMULATORS, SimConfig


def discrepancy_score(empirical_df, predicted: dict, quantiles=(.1, .3, .5, .7, .9)):
    """
    A single scalar summarising misfit, decomposed into an RT-quantile term
    and a DR-proportion term (returned separately so we can inspect which
    one drives differences between models -- see module docstring point 3).

    RT term: sum of squared differences between empirical and predicted RT
    quantiles, separately for correct/error responses, in seconds^2.
    DR term: squared difference in P(DR|correct) and P(DR|error).
    """
    is_err_emp = empirical_df["correct"].to_numpy() == 0
    is_err_pred = predicted["correct"] == 0

    def qdiff(rt_emp, mask_emp, rt_pred, mask_pred):
        if mask_emp.sum() < 5 or mask_pred.sum() < 5:
            return np.nan
        qe = np.quantile(rt_emp[mask_emp], quantiles)
        qp = np.quantile(rt_pred[mask_pred], quantiles)
        return float(np.sum((qe - qp) ** 2))

    rt_emp = empirical_df["rt"].to_numpy()
    rt_term = (
        qdiff(rt_emp, ~is_err_emp, predicted["rt"], ~is_err_pred) +
        qdiff(rt_emp, is_err_emp, predicted["rt"], is_err_pred)
    )

    def dr_rate(mask_emp_or_pred, dr):
        return dr[mask_emp_or_pred].mean() if mask_emp_or_pred.sum() > 0 else np.nan

    p_dr_cor_emp = dr_rate(~is_err_emp, empirical_df["dr"].to_numpy())
    p_dr_err_emp = dr_rate(is_err_emp, empirical_df["dr"].to_numpy())
    p_dr_cor_pred = dr_rate(~is_err_pred, predicted["dr"])
    p_dr_err_pred = dr_rate(is_err_pred, predicted["dr"])

    dr_term = (p_dr_cor_emp - p_dr_cor_pred) ** 2 + (p_dr_err_emp - p_dr_err_pred) ** 2

    return {"rt_term": rt_term, "dr_term": dr_term, "total": rt_term + dr_term}


def compare_models_on_participant(models: list[str], df, fits: dict[str, dict],
                                   pooled_predictions: dict[str, dict]) -> pd.DataFrame:
    """
    `fits` and `pooled_predictions` are dicts keyed by model name, e.g. as
    produced by application.fit_participant and
    application.posterior_predictive_cdf_plot (which already returns
    `pooled` predictive samples) for each of RDM/LI/LCA on the SAME
    participant's data.
    """
    rows = []
    for m in models:
        d = discrepancy_score(df, pooled_predictions[m])
        rows.append({"model": m, **d, "n_params": len(fits[m]["names"])})
    return pd.DataFrame(rows).sort_values("total")


def recovery_accuracy_table(recovery_results: dict[str, dict]) -> pd.DataFrame:
    """Side-by-side RMSE / correlation summary from validation.parameter_recovery
    outputs (one per model), for the "Recovery accuracy" comparison axis."""
    rows = []
    for model, res in recovery_results.items():
        for j, name in enumerate(res["names"]):
            true = res["theta_true"][:, j]
            est = res["post_mean"][:, j]
            r = np.corrcoef(true, est)[0, 1]
            rmse = np.sqrt(np.mean((true - est) ** 2))
            rows.append({"model": model, "parameter": name, "r": r, "rmse": rmse})
    return pd.DataFrame(rows)


def benchmark_simulation_speed(models=("RDM", "LI", "LCA"), n_trials=2000, n_reps=5,
                                cfg: SimConfig = SimConfig()):
    """
    Wall-clock timing of a single forward simulation per model, as a proxy
    for (a) training-time cost (more inhibition terms = more numpy ops per
    Euler step) and (b) a concrete number to contrast against the paper's
    PDA approach, which required simulating 10,000 trials PER density
    kernel PER likelihood evaluation PER MCMC step (i.e. many orders of
    magnitude more simulation calls than a one-off amortizer training run).
    """
    from priors import sample_prior
    rng = np.random.default_rng(0)
    rows = []
    for m in models:
        sim_fn = SIMULATORS[m]
        theta = sample_prior(m, 1, rng)[0]
        times = []
        for _ in range(n_reps):
            t0 = time.time()
            sim_fn(theta, n_trials, cfg=cfg, rng=rng)
            times.append(time.time() - t0)
        rows.append({
            "model": m, "n_trials": n_trials,
            "mean_time_s": float(np.mean(times)), "sd_time_s": float(np.std(times)),
        })
    return pd.DataFrame(rows)
