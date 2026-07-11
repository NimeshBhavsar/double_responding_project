# ---
# jupyter: {kernelspec: {name: python3, display_name: Python 3}}
# ---
#
# HOW TO OPEN THIS FILE AS A NOTEBOOK:
#   pip install jupytext
#   jupytext --to notebook main_project.py
#   jupyter lab main_project.ipynb
# (or just run it directly as a script: python main_project.py -- the
# `# %%` markers are Jupytext "light format" cell boundaries, recognised
# natively by VS Code / PyCharm / Spyder too.)

# %% [markdown]
# # Double Responses in Decision Tasks
# ### Simulation-Based Inference for Evidence Accumulation Models with a Double-Responding Extension
#
# **Course:** Simulation Based Inference, TU Dortmund University
# **Based on:** Evans, N. J., Dutilh, G., Wagenmakers, E.-J., & van der Maas, H. L. (2020).
# Double responding: A new constraint for models of speeded decision making.
# *Cognitive Psychology*, 121, 101292.
#
# **Team roles for this 3-person project** (suggested split -- adjust to taste,
# but keep the interfaces below stable so everyone can work in parallel):
#
# | Member | Owns | Files |
# |---|---|---|
# | A | Generative model: EAM dynamics, double-response extension, priors | `src/simulators.py`, `src/priors.py` |
# | B | SBI machinery: BayesFlow networks, training, calibration | `src/bayesflow_setup.py`, `src/validation.py` |
# | C | Empirical application: data wrangling, PPCs, model comparison, writeup | `src/data_utils.py`, `src/application.py`, `src/model_comparison.py` |
#
# The three modules only talk to each other through clean, documented function
# signatures (see each file's docstring), so training the networks (a
# multi-hour job best done overnight on one machine) doesn't block the other
# two people from writing simulator code or wrangling data in parallel.

# %%
import sys, os
sys.path.insert(0, os.path.join("..", "src"))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from simulators import SimConfig, PARAM_NAMES, SIMULATORS
from priors import sample_prior
import validation as val
import data_utils as du
import application as app
import model_comparison as mc

RNG = np.random.default_rng(2024)
FIGDIR = "../figures"
os.makedirs(FIGDIR, exist_ok=True)

# %% [markdown]
# ## 1. Introduction
#
# ### 1.1 Evidence Accumulation Models
# Evidence accumulation models (EAMs) explain speeded 2-alternative decisions
# as a noisy race between accumulators of evidence for each option, with a
# response triggered once one accumulator reaches a decision threshold.
# Different EAM variants encode different theoretical claims about *how*
# accumulators interact:
#   - no interaction ("independent races", e.g. the Racing Diffusion Model),
#   - **lateral inhibition**, where each accumulator's growth is suppressed by
#     how much evidence its competitor has already accumulated, and
#   - **leakage**, where accumulated evidence decays over time even without
#     competition, often combined with a biologically-motivated truncation of
#     evidence at zero (giving the Leaky Competing Accumulator, LCA; Usher &
#     McClelland, 2001).
#
# ### 1.2 Double Responses
# Evans et al. (2020) point out that participants occasionally emit a rapid
# *second* response for the OTHER alternative shortly (<250ms) after their
# first response -- a "double response". They argue this is a natural,
# easy-to-measure additional behavioural signature of the SAME decision
# process, if we assume evidence keeps accumulating briefly after the first
# threshold crossing (Fig. 1 of the paper). Because different EAM variants
# make very different predictions about how OFTEN this should happen --
# models without inhibition drastically over-predict double responses,
# because nothing stops the losing accumulator from also crossing threshold
# soon after -- double-response rates become a powerful additional
# constraint for distinguishing models that are otherwise very hard to tell
# apart from RT distributions alone ("model mimicry"; Donkin et al., 2011).
#
# ### 1.3 Why Simulation-Based Inference?
# Adding the double-response mechanism makes the likelihood of a full
# dataset intractable in closed form (see Eqs. 7-9 of the paper): it
# requires the joint density of (initial RT, initial choice, whether/when a
# second threshold crossing happens). The paper's own workaround was
# Probability Density Approximation (PDA) -- kernel-smoothing 10,000
# simulated trials into a likelihood surrogate -- nested inside DE-MCMC, and
# this whole expensive procedure had to be re-run from scratch for every
# participant and every model. **Amortized SBI (BayesFlow)** lets us instead
# train one neural posterior estimator per model, ONCE, across the full
# prior predictive distribution; after that, getting a posterior for any new
# participant's data is a single forward pass. This project reimplements a
# reduced version of the model comparison in Evans et al. (2020) -- three
# nested models (RDM -> LI -> LCA) -- using this amortized approach, and asks
# whether the paper's central conclusion (lateral inhibition is needed to
# avoid over-predicting double responses) survives under this different,
# fully Bayesian, likelihood-free inference framework.

# %% [markdown]
# ## 2. Models
#
# Implemented in `src/simulators.py`. All three share:
#   - Euler-Maruyama integration of a 2-accumulator race (Eq. 1),
#   - starting-point variability ~ Uniform(0, A),
#   - the "primary definition" of double responding (Fig. 1B/C/D): evidence
#     keeps accumulating after the first response; a second response is
#     triggered if the LOSING accumulator also crosses threshold within
#     `dr_window` (250ms) seconds.
#
# | Model | Extra mechanism | Extra parameter(s) |
# |---|---|---|
# | RDM | none (baseline) | -- |
# | LI  | lateral inhibition (Eq. 3) | `beta` |
# | LCA | + leakage (Eq. 4) + truncation at 0 | `beta`, `lam` |
#
# **Scope decision (flagged):** the full paper fits 9 models (also including
# feed-forward inhibition variants like the diffusion model and
# Ornstein-Uhlenbeck process). The project brief asks specifically for
# RDM/LI/LCA, which happens to span exactly the theoretical axis the paper's
# own discussion foregrounds as most important (no inhibition -> lateral
# inhibition -> lateral inhibition+leakage), so we don't think anything
# essential is lost by leaving out the feed-forward-inhibition branch --
# but it's worth a sentence in the writeup acknowledging the narrower scope.

cfg = SimConfig(dt=0.002, max_time=3.0, dr_window=0.25)
print("Parameters per model:", PARAM_NAMES)

# %% [markdown]
# ## 3. Simulator
#
# ### 3.1 Sanity check against the paper's qualitative benchmarks
# Before trusting any inference built on top of the simulator, we check it
# reproduces the paper's own descriptive findings (Section 2.2.1, Table 2):
# (a) RT distributions are positively skewed, (b) double responses are RARE,
# (c) double responses occur much more often after ERRORS than after correct
# responses, and (d) models WITHOUT inhibition should massively
# over-predict double responses relative to LI/LCA (this is the paper's
# headline qualitative result, Fig. 5 vs Fig. 7/8).

# %%
theta_demo = {
    "RDM": np.array([2.5, 1.0, 1.3, 0.3, 0.4]),
    "LI":  np.array([2.5, 1.0, 1.3, 0.3, 0.4, 1.5]),
    "LCA": np.array([2.5, 1.0, 1.3, 0.3, 0.4, 1.5, 1.0]),
}
rows = []
for m, th in theta_demo.items():
    out = SIMULATORS[m](th, 5000, cfg=cfg, rng=RNG)
    is_err = out["correct"] == 0
    rows.append({
        "model": m, "accuracy": out["correct"].mean(), "MRT": out["rt"].mean(),
        "P(DR)": out["dr"].mean(),
        "P(DR|error)": out["dr"][is_err].mean(),
        "P(DR|correct)": out["dr"][~is_err].mean(),
    })
benchmark_table = pd.DataFrame(rows)
print(benchmark_table.round(4))
# EXPECTATION (confirmed in sanity_check.py during development): RDM's
# P(DR) should be several times larger than LI's and LCA's, at matched
# drift/threshold/non-decision-time parameters -- this is the qualitative
# signature the whole project hinges on.

# %% [markdown]
# ### 3.2 Prior-predictive check
# We also verify the *prior*, not just one hand-picked parameter vector,
# produces paper-like data across its whole plausible range.

# %%
for m in ["RDM", "LI", "LCA"]:
    val.prior_predictive_check(m, n_draws=15, n_trials=2000, cfg=cfg, rng=RNG,
                                savepath=f"{FIGDIR}/ppc_prior_{m}.png")
plt.close("all")
print("Prior predictive figures saved to", FIGDIR)

# %% [markdown]
# ## 4. Simulation-Based Inference with BayesFlow
#
# See `src/bayesflow_setup.py`. Summary: a permutation-invariant DeepSet
# summary network compresses a set of (rt, choice, dr, drt) trials into a
# fixed-size embedding; a coupling-flow inference network maps that
# embedding + Gaussian noise to posterior samples over the model's
# parameters. Training alternates: sample theta ~ prior -> simulate a
# dataset -> update the networks to increase the log-density they assign to
# the true theta given the simulated data (this is the standard neural
# posterior estimation / normalizing-flow training objective).
#
# **This step requires `pip install bayesflow` and, realistically, a GPU** --
# it was NOT run inside this sandbox (no internet access here). Uncomment
# and run this cell in your own environment. Start with a SMALL
# `epochs`/`iterations_per_epoch` to confirm the loss decreases and shapes
# match before committing to a long training run.

# %%
from bayesflow_setup import train_model
workflows, histories, times = {}, {}, {}
for m in ["RDM", "LI", "LCA"]:
    wf, hist, elapsed = train_model(m, n_trials=400, epochs=60,
                                     iterations_per_epoch=250, batch_size=32, cfg=cfg)
    workflows[m], histories[m], times[m] = wf, hist, elapsed
    wf.approximator.save(f"../results/{m}_approximator.keras")  # adjust to your bf version's API

# %% [markdown]
# ## 5. Validation
#
# ### 5.1 Simulator verification -- done above (Section 3).
#
# ### 5.2 Parameter recovery
# Once a workflow is trained, wrap it with `validation.bf_posterior_sampler`
# and run `validation.parameter_recovery`. Below we demonstrate the FULL
# plumbing (plots, RMSE/correlation reporting) with a placeholder
# "posterior" (Gaussian noise around the true value) purely so the pipeline
# can be verified end-to-end without a trained network -- replace
# `dummy_sampler` with `val.bf_posterior_sampler(workflows[m], m)` once
# training is done. DO NOT report numbers from the dummy sampler as results.

# %%
recovery_results = {}
for m in ["RDM", "LI", "LCA"]:
    def make_dummy(model_name):
        def sampler(x, n_samples):
            # placeholder only: see markdown warning above
            raise NotImplementedError(
                "Replace with val.bf_posterior_sampler(workflows[m], m) "
                "once BayesFlow training (Section 4) has been run."
            )
        return sampler
    # recovery_results[m] = val.parameter_recovery(
    #     m, val.bf_posterior_sampler(workflows[m], m), n_datasets=200,
    #     n_trials=400, cfg=cfg, rng=RNG, savepath=f"{FIGDIR}/recovery_{m}.png")
    pass
print("Parameter recovery: run after Section 4 training completes.")

# %% [markdown]
# ### 5.3 Calibration diagnostics (SBC)
# Same story: call `validation.run_sbc(model, val.bf_posterior_sampler(...), ...)`
# for each model after training and inspect the rank histograms
# (`{FIGDIR}/sbc_{model}.png`) -- flat histograms indicate a
# well-calibrated amortizer; U-shapes mean overconfident posteriors
# (common failure mode with too little training or too small a summary
# network); dome shapes mean underconfident posteriors.

# %% [markdown]
# ## 6. Application to Evans et al. (2020)
#
# **FLAG:** real data must be downloaded from https://osf.io/7jmb2/ and
# placed as tidy CSVs in `data/raw/` (see `src/data_utils.py` docstring for
# the exact expected schema, and write a small conversion script if the OSF
# files come in a different format). Until then we demonstrate the fitting
# + posterior-predictive-check pipeline on a clearly-labelled SYNTHETIC
# placeholder dataset generated from our own simulator with known
# ground-truth parameters.

# %%
participant_df = du.synthetic_placeholder_dataset("LI", n_trials=3000, cfg=cfg, rng=RNG)
print("Placeholder participant summary stats:", du.summary_stats(participant_df))
print("(This is a placeholder — replace with a real participant's CSV via "
      "du.load_real_data('data/raw/participant_S1.csv') once available.)")

# Real-data version (uncomment once data/raw/*.csv exist):
# real_files = du.list_participant_files("../data/raw")
# participant_df = du.load_real_data(real_files[0])

# %% [markdown]
# ### 6.1 - 6.3 Fit RDM / LI / LCA to this participant + posterior predictive checks
# Again gated on Section 4's trained networks; shown here with the
# noise-around-truth dummy sampler purely to exercise the code path
# (see Sections 4-5 warnings).

# %%
true_theta = participant_df.attrs["true_theta"]
theta_guess_by_model = {
    "RDM": true_theta[:5],
    "LI": true_theta,
    "LCA": np.append(true_theta, 0.8),
}
fits, pooled_preds = {}, {}
for m in ["RDM", "LI", "LCA"]:
    sampler = val.dummy_posterior_sampler_factory(m, theta_guess_by_model[m],
                                                    noise_scale=0.12, rng=RNG)
    fits[m] = app.fit_participant(m, participant_df, sampler,
                                   n_posterior_samples=500, rng=RNG)
    fig, pooled_preds[m] = app.posterior_predictive_cdf_plot(
        m, participant_df, fits[m], n_ppc_draws=25, n_sim_trials=10000,
        cfg=cfg, rng=RNG, participant_label="(placeholder participant)",
        savepath=f"{FIGDIR}/ppc_cdf_{m}_placeholder.png")
    plt.close(fig)
    print(f"\n[{m}] posterior summary:")
    print(fits[m]["summary"].round(3))

# %% [markdown]
# ## 7. Model Comparison
#
# ### 7.1 Posterior predictive performance (+ isolating the DR-specific term)

# %%
comparison_table = mc.compare_models_on_participant(["RDM", "LI", "LCA"],
                                                       participant_df, fits, pooled_preds)
print(comparison_table)
# Interpretation template for the writeup: if `dr_term` differs much more
# between models than `rt_term`, that directly supports the paper's claim
# that RT distributions alone barely distinguish these models, and it's the
# double-response data specifically doing the constraining work.

# %% [markdown]
# ### 7.2 Recovery accuracy summary (fill in once Section 5.2 has real results)

# %%
# recovery_table = mc.recovery_accuracy_table(recovery_results)
# print(recovery_table)

# %% [markdown]
# ### 7.3 Computational efficiency
# Concrete numbers to cite when contrasting with the paper's PDA+DE-MCMC
# approach (5 independent fits x 50 kept posterior draws x pseudo-likelihood
# averaging over 50 simulated repeats, EACH simulating 10,000 trials --
# i.e. tens of millions of simulated trials PER PARTICIPANT PER MODEL in
# the original paper, repeated for every new participant). Amortized SBI
# pays a large one-off training cost per model but then a tiny cost per
# additional participant.

# %%
speed_table = mc.benchmark_simulation_speed(n_trials=2000, n_reps=5, cfg=cfg)
print(speed_table)
print("\nAdd wall-clock BayesFlow training time (Section 4, `times` dict) and "
      "per-participant amortized-inference time here once available.")

# %% [markdown]
# ## 8. Discussion
#
# Fill in after real results are available. Guiding questions from the
# project brief, with pointers to where the relevant evidence lives:
#
# - **Does incorporating lateral inhibition improve inference?**
#   Compare `comparison_table["dr_term"]` for LI/LCA vs RDM (Section 7.1)
#   and the recovery RMSE/`r` in `recovery_table` (Section 7.2) across
#   models -- also revisit Section 3's prior-predictive over-prediction of
#   double responses for RDM, which is the mechanistic reason we'd expect
#   this in the first place (Section 2.2.3 of the paper explains WHY:
#   lateral inhibition suppresses the losing accumulator right after an
#   error, RDM does not).
# - **Is leakage necessary?** Compare LI vs LCA specifically -- the paper's
#   own finding (Section 2.2.2-2.2.3) is that lateral inhibition is doing
#   most of the work and leakage alone (without inhibition) does much worse,
#   which our `Leak`-only condition would need to test if extended (not in
#   current 3-model scope -- possible "further work" bullet).
# - **What additional information do double responses provide beyond
#   RT/choice?** Compare model rankings using `rt_term` alone vs. `total`
#   (Section 7.1) -- if rankings change once `dr_term` is included, that's
#   the answer.
#
# ### 8.1 Robustness checks worth adding (extra depth for a 3-person project)
# - **Alternative double-response definition** (paper Section 2.2.4, Fig.
#   13): rerun Sections 3/6/7 with `SimConfig(alternative_definition=True)`.
#   The paper found this specifically helps models WITHOUT inhibition look
#   much more competitive -- an important caveat on how strong the "lateral
#   inhibition wins" conclusion really is, and a good thing for a 3-person
#   team to split off as an independent sub-analysis.
# - **Trial-count sensitivity**: Experiment 1 has ~10,000 trials/participant,
#   Experiment 2 has 22-923 (Tables 5-6 of the paper) -- since double
#   responses are RARE events, posterior precision on `beta`/`lam` should
#   degrade a lot at low trial counts. Worth a small simulation study:
#   `parameter_recovery(..., n_trials=X)` for X in {50, 200, 1000, 5000}.
# - **Prior sensitivity**: refit with a deliberately wider/narrower prior
#   (edit `priors.py`) and check posterior means for a few real participants
#   don't move much -- standard prior-sensitivity due diligence, cheap to do
#   once training infrastructure exists.

print("\nNotebook complete. Fill in Sections 4-8 with real BayesFlow-trained "
      "results once the package is installed and Evans et al. (2020) data "
      "is downloaded from https://osf.io/7jmb2/.")

# %%
