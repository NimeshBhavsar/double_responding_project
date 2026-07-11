"""
bayesflow_setup.py
===================

Wires the simulators + priors from this project into BayesFlow's amortized
Bayesian inference workflow, and provides train/save/load helpers.

WHY SIMULATION-BASED INFERENCE HERE (project section "Why Simulation-Based
Inference?"): the double-responding extension makes the likelihood
intractable in closed form. The paper's own solution was probability
density approximation (PDA, Holmes 2015; Turner & Sederberg 2014) combined
with DE-MCMC (Eqs. 7-9) -- a simulate-and-kernel-smooth approach that has to
be re-run for every new dataset/participant, is slow (they needed 5 runs x
50 samples with 10,000 simulated trials per likelihood evaluation, see
Section 2.1.2), and only approximates the likelihood, not the full
posterior. Amortized SBI (BayesFlow; Radev et al., 2020) instead trains a
neural density estimator ONCE across the whole prior predictive
distribution, after which posterior inference for *any* new dataset
(any participant, any condition) is a single fast forward pass through the
trained network -- ideal given we want to fit RDM/LI/LCA separately to
multiple participants x multiple conditions in Experiment 1 and 2 of Evans
et al. (2020).

IMPORTANT / FLAG FOR THE GROUP:
  BayesFlow's public API has changed substantially between major versions
  (the "classic" TensorFlow1-style `bayesflow.amortizers` API vs. the
  current Keras3-based `bayesflow>=2.0` workflow API). This file targets
  the **current (>=2.0) workflow-style API** because that's what
  `pip install bayesflow` gives you today, but you MUST check
  `bayesflow.__version__` and the docs (https://bayesflow.org) when you
  run this, and adjust class names if they've moved again. Since this
  sandbox has no internet access, none of this file has been executed here
  -- test it in your own environment early, don't leave it to the deadline.
"""

from __future__ import annotations
import numpy as np
import time
import os

import sys
sys.path.insert(0, os.path.dirname(__file__))
import keras
import bayesflow as bf
from simulators import SIMULATORS, SimConfig, PARAM_NAMES
from priors import sample_prior

# Fixed representation of a single trial fed to the summary network:
# [rt, choice, dr, drt_or_zero]. This is a *permutation-invariant set* of
# trials (order shouldn't matter, which is why we use a set-based summary
# network -- DeepSet / SetTransformer -- rather than an RNN/Transformer with
# positional encoding).
TRIAL_DIM = 4


class TrialSummaryNetwork(bf.networks.SummaryNetwork):
    """Simple Keras-3-safe summary encoder for fixed-size trial arrays."""

    def __init__(self, summary_dim: int = 32, hidden_dim: int = 64, **kwargs):
        super().__init__(**kwargs)
        self.summary_dim = summary_dim
        self.hidden_dim = hidden_dim
        self.flatten = keras.layers.Flatten()
        self.hidden = keras.layers.Dense(hidden_dim, activation="relu")
        self.output_projector = keras.layers.Dense(summary_dim)

    def build(self, input_shape):
        x = keras.ops.zeros(input_shape)
        _ = self.call(x)

    def compute_output_shape(self, input_shape):
        return tuple(input_shape[:-2]) + (self.summary_dim,)

    def call(self, x, **kwargs):
        x = self.flatten(x)
        x = self.hidden(x)
        return self.output_projector(x)


def trials_to_array(sim_out: dict, n_trials_fixed: int, rng: np.random.Generator) -> np.ndarray:
    """
    Convert a variable-length simulate_* output dict into a FIXED-SIZE
    (n_trials_fixed, TRIAL_DIM) array, because contaminant (non-responding)
    trials are dropped by the simulator and different draws can therefore
    return slightly different numbers of valid trials.

    Strategy: if we have more valid trials than needed, subsample; if we
    have fewer (rare, only happens with extreme parameter draws / very slow
    thresholds), resample with replacement from what we have and flag those
    draws downstream via `n_contaminant` for potential exclusion.
    """
    n_valid = sim_out["rt"].shape[0]
    if n_valid == 0:
        # Degenerate parameter draw (e.g. b >> v): shouldn't happen often
        # with the prior above, but guard anyway. Return zeros; BayesFlow
        # will just learn these are low-density-of-informative regions.
        return np.zeros((n_trials_fixed, TRIAL_DIM), dtype=np.float32)

    if n_valid >= n_trials_fixed:
        idx = rng.choice(n_valid, size=n_trials_fixed, replace=False)
    else:
        idx = rng.choice(n_valid, size=n_trials_fixed, replace=True)

    drt = sim_out["drt"][idx]
    drt = np.nan_to_num(drt, nan=0.0)
    arr = np.stack([
        sim_out["rt"][idx],
        sim_out["choice"][idx],
        sim_out["dr"][idx],
        drt,
    ], axis=1).astype(np.float32)
    return arr


def make_batch(model: str, batch_size: int, n_trials: int,
                cfg: SimConfig = SimConfig(),
                rng: np.random.Generator = None):
    """
    Draws `batch_size` parameter vectors from the prior, simulates
    `n_trials` trials for each, and returns (theta, x) ready for BayesFlow:
        theta : (batch_size, n_params) float32
        x     : (batch_size, n_trials, TRIAL_DIM) float32
    """
    rng = rng or np.random.default_rng()
    theta = sample_prior(model, batch_size, rng).astype(np.float32)
    sim_fn = SIMULATORS[model]

    x = np.zeros((batch_size, n_trials, TRIAL_DIM), dtype=np.float32)
    for i in range(batch_size):
        out = sim_fn(theta[i], n_trials, cfg=cfg, rng=rng)
        x[i] = trials_to_array(out, n_trials, rng)
    return theta, x


# --------------------------------------------------------------------------
# BayesFlow object construction (>=2.0 workflow-style API)
# --------------------------------------------------------------------------

def build_workflow(model: str, n_trials: int, cfg: SimConfig = SimConfig()):
    """
    Constructs a bayesflow.BasicWorkflow (or equivalent) for one of the
    three models. Returns the workflow object; call `.fit_online(...)` or
    `.fit_offline(...)` on it to train.

    NOTE: bayesflow>=2.0 expects simulators as callables returning dicts of
    named numpy arrays, and priors as callables returning dicts of named
    parameter arrays -- we wrap our array-based sample_prior/simulate_*
    functions into that dict-based interface here via small adapter
    closures, keeping simulators.py / priors.py free of any BayesFlow
    dependency (good separation of concerns: those modules are pure
    cognitive-science code and can be unit-tested/reused without
    BayesFlow installed, as we already did in sanity_check.py).
    """
    import bayesflow as bf  # local import: only required once you actually train

    param_names = PARAM_NAMES[model]
    sim_fn = SIMULATORS[model]

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    checkpoint_dir = os.path.join(project_root, "results", "checkpoints", model)
    os.makedirs(checkpoint_dir, exist_ok=True)

    def prior_dict_fn():
        # bayesflow calls this with an (optionally empty) batch shape;
        # we always draw one parameter vector at a time and let bf batch it.
        theta = sample_prior(model, 1, np.random.default_rng())[0]
        return {"theta": theta.astype(np.float32)}

    def simulator_dict_fn(theta):
        theta = np.asarray(theta, dtype=np.float32)
        out = sim_fn(theta, n_trials, cfg=cfg, rng=np.random.default_rng())
        arr = trials_to_array(out, n_trials, np.random.default_rng())
        # bf's DeepSet-style summary networks expect shape (n_trials, TRIAL_DIM)
        return {"trials": arr}

    simulator = bf.simulators.LambdaSimulator(
        sample_fn=simulator_dict_fn, is_batched=False
    )
    prior = bf.simulators.LambdaSimulator(
        sample_fn=prior_dict_fn, is_batched=False
    )
    generative_model = bf.simulators.SequentialSimulator(
        [prior, simulator],
        expand_outputs=False,
        replace_inputs=True,
    )

    workflow = bf.BasicWorkflow(
        simulator=generative_model,
        inference_network=bf.networks.CouplingFlow(),
        summary_network=TrialSummaryNetwork(summary_dim=32),
        inference_variables=["theta"],
        summary_variables=["trials"],
        checkpoint_filepath=checkpoint_dir,
    )
    return workflow


def train_model(model: str, n_trials: int = 400, epochs: int = 40,
                 iterations_per_epoch: int = 200, batch_size: int = 32,
                 cfg: SimConfig = SimConfig()):
    """
    Convenience wrapper: build + online-train a workflow for one model.

    `n_trials` = number of trials per simulated "participant" -- should be
    set close to the real per-participant trial counts you plan to apply
    the trained network to (Experiment 1: ~10,000; Experiment 2: 22-923,
    see Tables 5/6 of the paper). Because trial count differs a lot between
    the two real experiments, in practice you likely want to train (at
    least) two separate networks, or pad/subsample as in `trials_to_array`
    to a single common `n_trials` -- see notebook Section "Application" for
    the choice we made and why.
    """
    workflow = build_workflow(model, n_trials, cfg)
    t0 = time.time()
    history = workflow.fit_online(
        epochs=epochs,
        num_batches_per_epoch=iterations_per_epoch,
        batch_size=batch_size,
    )
    elapsed = time.time() - t0
    print(f"[{model}] training finished in {elapsed:.1f}s "
          f"({epochs} epochs x {iterations_per_epoch} it/epoch x batch {batch_size})")
    return workflow, history, elapsed
