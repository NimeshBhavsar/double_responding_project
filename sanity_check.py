import sys
sys.path.insert(0, "src")
import numpy as np
from simulators import simulate_rdm, simulate_li, simulate_lca, SimConfig

rng = np.random.default_rng(0)
cfg = SimConfig(dt=0.002, max_time=3.0, dr_window=0.25)
n = 5000

theta_rdm = np.array([2.5, 1.0, 1.3, 0.3, 0.4])
theta_li = np.array([2.5, 1.0, 1.3, 0.3, 0.4, 1.5])
theta_lca = np.array([2.5, 1.0, 1.3, 0.3, 0.4, 1.5, 1.0])

for name, fn, th in [("RDM", simulate_rdm, theta_rdm),
                      ("LI", simulate_li, theta_li),
                      ("LCA", simulate_lca, theta_lca)]:
    out = fn(th, n, cfg=cfg, rng=rng)
    acc = out["correct"].mean()
    mrt = out["rt"].mean()
    p_dr = out["dr"].mean()
    is_err = out["correct"] == 0
    p_dr_err = out["dr"][is_err].mean() if is_err.sum() > 0 else float("nan")
    p_dr_cor = out["dr"][~is_err].mean() if (~is_err).sum() > 0 else float("nan")
    skew_rt = ((out["rt"] - out["rt"].mean()) ** 3).mean() / out["rt"].std() ** 3
    print(f"{name}: acc={acc:.3f} mrt={mrt:.3f} p_dr={p_dr:.4f} "
          f"p_dr|err={p_dr_err:.4f} p_dr|cor={p_dr_cor:.4f} "
          f"rt_skew={skew_rt:.2f} contaminants={out['n_contaminant']}")
