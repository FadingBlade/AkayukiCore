"""Test 9b: auto-labeller with dash masking (the version in the doc)."""
import numpy as np
def time_to_impact_labels(windup_active, impact, dashed, fps=60, horizon_s=1.0):
    n, H = len(impact), int(horizon_s * fps)
    nxt = np.full(n, np.inf); last = np.inf
    for i in range(n - 1, -1, -1):
        if impact[i]: last = i
        nxt[i] = last - i
    tti = np.where(nxt <= H, nxt / fps, np.nan)
    feint = windup_active & np.isnan(tti) & ~dashed
    mask = windup_active & ~(dashed & np.isnan(tti))
    return tti, feint, mask
n = 300; w = np.zeros(n, bool); imp = np.zeros(n, bool); d = np.zeros(n, bool)
w[10:30] = True; imp[31] = True             # real attack
w[100:120] = True                           # feint
w[200:220] = True; d[205:215] = True        # dodged attack: no impact because you dashed
tti, feint, mask = time_to_impact_labels(w, imp, d)
assert abs(tti[10] - 21/60) < 1e-9
assert feint[100:120].all() and not feint[10:30].any()
assert not feint[205:215].any() and not mask[205:215].any()   # dodge not mislabelled as feint
assert mask[10:30].all() and mask[100:120].all()
print("auto-label + dash-mask test passed: attack TTI", round(tti[10]*1000), "ms; feint frames", int(feint.sum()), "; dodge frames masked", int((w & ~mask).sum()))
