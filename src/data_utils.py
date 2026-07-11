"""
data_utils.py
=============

FLAG FOR THE GROUP (important, read first): this sandbox has no internet
access, so the real data from Evans et al. (2020) could not be downloaded
here. The paper's OSF repository is:

    https://osf.io/7jmb2/

which should contain the raw trial-level data (and original R/analysis
code) for:
    Experiment 1 -- Dutilh, Vandekerckhove, Tuerlinckx & Wagenmakers (2009):
                     4 participants x 10,000 trials, lexical decision task.
    Experiment 2 -- Dutilh, Forstmann, Vandekerckhove & Wagenmakers (2013):
                     15 young participants x 2 sessions (speed/accuracy) of
                     a random-dot-motion task, 22-923 trials per
                     participant/condition (see Tables 5-6 of the paper).

One of you should download this before the application stage and place the
raw files in `data/raw/`. `load_real_data()` below expects a tidy long-format
CSV per participant with (at minimum) these columns:

    trial, rt, choice, correct, dr, drt

    rt      : initial response time in SECONDS
    choice  : 0/1 (which alternative was chosen)
    correct : 0/1 (was the initial response correct)
    dr      : 0/1 (was there a double response within 250ms)
    drt     : double response time in seconds RELATIVE TO rt (NaN if dr==0)

If the OSF files come in a different format (likely, since this is an older
dataset possibly in .RData / matlab format), write a small conversion
script in `scripts/convert_osf_data.py` (not included here, since we don't
have the files to inspect) and have it write out the tidy CSV format above.

Until that's done, `synthetic_placeholder_dataset()` generates data FROM OUR
OWN simulator with known ground-truth parameters, so the rest of the
pipeline (application.py, model_comparison.py) can be developed, tested and
even demoed before the real data is in hand. Results based on the
placeholder must NOT be reported as findings about the real experiments in
the writeup -- they only demonstrate the pipeline works.
"""

from __future__ import annotations
import os
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, os.path.dirname(__file__))
from simulators import SIMULATORS, SimConfig


REQUIRED_COLUMNS = ["rt", "choice", "correct", "dr", "drt"]


def load_real_data(csv_path: str) -> pd.DataFrame:
    """Load one participant's tidy CSV (see module docstring for schema)."""
    df = pd.read_csv(csv_path)
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(
            f"{csv_path} is missing required columns {missing}. "
            "See data_utils.py docstring for the expected schema and write "
            "a conversion script from the raw OSF files if needed."
        )
    return df


def summary_stats(df: pd.DataFrame) -> dict:
    """
    Reproduces the descriptive statistics reported in Table 2 / Tables 5-6
    of the paper, for a quick empirical sanity check against the original
    article before/after fitting models.
    """
    is_err = df["correct"] == 0
    return {
        "n_trials": len(df),
        "mrt": df["rt"].mean(),
        "p_correct": df["correct"].mean(),
        "p_dr": df["dr"].mean(),
        "p_dr_given_correct": df.loc[~is_err, "dr"].mean() if (~is_err).sum() else np.nan,
        "p_dr_given_error": df.loc[is_err, "dr"].mean() if is_err.sum() else np.nan,
        "p_correct_given_dr": df.loc[df["dr"] == 1, "correct"].mean() if (df["dr"] == 1).sum() else np.nan,
    }


def synthetic_placeholder_dataset(model: str = "LCA", n_trials: int = 2000,
                                   theta: np.ndarray = None,
                                   cfg: SimConfig = SimConfig(),
                                   rng: np.random.Generator = None) -> pd.DataFrame:
    """
    Generates a stand-in "fake participant" dataset using our own simulator
    with plausible, EXPLICITLY KNOWN parameters, so the application &
    model-comparison code can be built/tested before real data arrives.
    This is a placeholder ONLY -- see module docstring.
    """
    rng = rng or np.random.default_rng(42)
    if theta is None:
        # plausible "speed emphasis"-like parameters, loosely in the range
        # reported for Experiment 1 (MRT ~0.4-0.6s, accuracy ~0.7-0.95,
        # rare double responses concentrated after errors)
        theta = {
            "RDM": np.array([2.6, 1.0, 1.2, 0.28, 0.4]),
            "LI":  np.array([2.6, 1.0, 1.2, 0.28, 0.4, 1.3]),
            "LCA": np.array([2.6, 1.0, 1.2, 0.28, 0.4, 1.3, 0.9]),
        }[model]

    out = SIMULATORS[model](theta, n_trials, cfg=cfg, rng=rng)
    df = pd.DataFrame({
        "rt": out["rt"],
        "choice": out["choice"],
        "correct": out["correct"],
        "dr": out["dr"],
        "drt": out["drt"],
    })
    df.attrs["true_theta"] = theta
    df.attrs["true_model"] = model
    df.attrs["is_placeholder"] = True
    return df


def list_participant_files(data_dir: str = "data/raw") -> list[str]:
    """Convenience helper once real data is in `data/raw/*.csv`."""
    if not os.path.isdir(data_dir):
        return []
    return sorted(
        os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(".csv")
    )
