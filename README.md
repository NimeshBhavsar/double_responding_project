# Double Responses in Decision Tasks — Simulation-Based Inference Project

Course: *Simulation Based Inference*, TU Dortmund University
Lecturer: Simon Kucharský
Based on: Evans, Dutilh, Wagenmakers & van der Maas (2020), *Cognitive Psychology*, 121, 101292.

## What this is

A from-scratch reimplementation of a reduced version of Evans et al. (2020)'s
model comparison — three nested evidence accumulation models (RDM → LI → LCA)
extended to jointly predict choice, RT, *and* "double responding" — fit with
amortized simulation-based inference (BayesFlow) instead of the paper's own
PDA + DE-MCMC approach.

## Status / what's actually been run vs. what's written-but-untested

This codebase was developed in a sandbox **without internet access**, which
has two consequences you should know about before your first team meeting:

1. **`bayesflow` is not installed here and none of `src/bayesflow_setup.py`
   has actually been executed.** Everything else (`simulators.py`,
   `priors.py`, `validation.py`'s plotting/statistics logic,
   `data_utils.py`, `application.py`, `model_comparison.py`) *has* been run
   and verified — including a full dry-run of `notebooks/main_project.py`
   end to end. Install `bayesflow` (`pip install bayesflow`, check
   `bayesflow.__version__` against the docs at https://bayesflow.org since
   the API has moved between major versions) and be prepared to adjust
   class/argument names in `build_workflow()`.
2. **The real Evans et al. (2020) data has not been downloaded** (OSF:
   https://osf.io/7jmb2/). `src/data_utils.py` documents the exact tidy CSV
   schema the rest of the pipeline expects; write a small conversion script
   once you've looked at the raw files. Until then, `synthetic_placeholder_dataset()`
   generates data from our own simulator with known parameters, purely to
   keep the rest of the pipeline testable.

**The good news:** the simulator was checked against the paper's own
qualitative benchmarks (Section 2.2.1) and reproduces them convincingly —
run `python sanity_check.py` — most notably that RDM (no inhibition)
over-predicts double responses by ~5-9x relative to LI/LCA, which is the
paper's central finding and the whole reason this project is interesting.

## Structure

```
double_responding_project/
├── README.md                  <- you are here
├── requirements.txt
├── sanity_check.py             <- standalone smoke test of the simulator (no deps beyond numpy/scipy)
├── src/
│   ├── simulators.py            <- generative model: RDM / LI / LCA + double-response extension
│   ├── priors.py                <- prior distributions
│   ├── bayesflow_setup.py       <- BayesFlow network/training wiring  [UNTESTED, see above]
│   ├── validation.py            <- prior-predictive checks, parameter recovery, SBC
│   ├── data_utils.py            <- real-data loader (schema documented) + synthetic placeholder
│   ├── application.py           <- fit a participant, posterior-predictive CDF plots
│   └── model_comparison.py      <- discrepancy scores, recovery table, speed benchmarking
├── notebooks/
│   └── main_project.py          <- full project narrative, jupytext light-format
├── data/
│   └── raw/                     <- put downloaded/converted OSF CSVs here
├── figures/                     <- generated plots land here
└── results/                     <- trained-network checkpoints, tables
```

## Suggested division of labour (3 people)

| Person | Focus | Files |
|---|---|---|
| A | Cognitive model: EAM dynamics, double-response mechanism, priors, simulator verification | `simulators.py`, `priors.py`, Sections 2-3 of the notebook |
| B | SBI machinery: BayesFlow networks, training, calibration/recovery diagnostics | `bayesflow_setup.py`, `validation.py`, Sections 4-5 |
| C | Empirics: real-data wrangling, posterior-predictive checks, model comparison, writeup | `data_utils.py`, `application.py`, `model_comparison.py`, Sections 6-8 |

Interfaces between these three areas are deliberately narrow (a
`posterior_sampler(x, n_samples) -> array` callable is the *only* thing
`validation.py`/`application.py` need from B's trained networks), so A and C
can develop and test against `validation.dummy_posterior_sampler_factory`
while B is still training, rather than blocking on each other.

## Quick start

```bash
pip install -r requirements.txt
python sanity_check.py                       # verify simulator (numpy/scipy only)
python -c "import sys; sys.path.insert(0,'src'); ..."   # explore interactively
jupytext --to notebook notebooks/main_project.py        # optional: get a real .ipynb
```

Then, once `bayesflow` is installed and you have GPU access:
1. Uncomment Section 4 of `notebooks/main_project.py` and train the three networks.
2. Swap every `val.dummy_posterior_sampler_factory(...)` call for
   `val.bf_posterior_sampler(workflows[m], m)`.
3. Download + convert the real data into `data/raw/*.csv`, swap
   `du.synthetic_placeholder_dataset(...)` for `du.load_real_data(...)`.
4. Re-run Sections 5-8 for the real results.

## Known simplifications / things to flag in the writeup

- Only 3 of the paper's 9 models are implemented (RDM, LI, LCA), per the
  project brief — the feed-forward-inhibition branch (DM, OU, FFI, FFI+Leak)
  is left out.
- Only the "primary" double-response trigger definition is used in the main
  pipeline; the "alternative definition" (Fig. 13 of the paper) is
  implemented as a config flag (`SimConfig(alternative_definition=True)`)
  but treated as an optional robustness-check section, not the headline
  result — the paper shows this choice matters a lot for the RDM/Leak
  models specifically.
- Only starting-point variability is included as between-trial noise by
  default (matches the paper's baseline models); drift-rate and
  non-decision-time variability are not currently exposed as extra free
  parameters (the paper's Section 2.2.4 "three between-trial variability
  parameters" extension) — flagged as a possible extension if time allows.
- `model_comparison.py`'s `discrepancy_score` is a simple sum-of-squared-
  quantile-differences metric, not a formal Bayesian model-selection
  criterion (no marginal likelihood is available from BayesFlow's amortized
  posteriors directly) — good enough to rank models qualitatively as the
  paper's own BIC-based comparison does, but say explicitly in the writeup
  that it isn't a Bayes factor.
