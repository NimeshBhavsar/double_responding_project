# Data goes here

Download the raw trial-level data from the Evans et al. (2020) OSF repo:

    https://osf.io/7jmb2/

covering:
  - Experiment 1: Dutilh, Vandekerckhove, Tuerlinckx & Wagenmakers (2009)
    lexical decision task, 4 participants x 10,000 trials
  - Experiment 2: Dutilh, Forstmann, Vandekerckhove & Wagenmakers (2013)
    random dot motion task, 15 young participants x 2 sessions

Convert each participant/condition to a tidy CSV in THIS folder with columns:

    rt, choice, correct, dr, drt

    rt      : initial response time in SECONDS
    choice  : 0/1
    correct : 0/1 (was the initial response correct)
    dr      : 0/1 (double response within 250ms of the initial response)
    drt     : double response time in seconds, relative to rt (blank/NaN if dr==0)

See `src/data_utils.py` for the loader (`load_real_data`) that expects this
schema, and `summary_stats()` to sanity-check your conversion against
Table 2 / Tables 5-6 of the paper before fitting anything.
