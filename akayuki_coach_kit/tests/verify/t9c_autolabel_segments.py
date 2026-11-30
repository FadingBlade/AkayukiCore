"""Test 9c: auto-labeller, segment-level dash masking (fixed version)."""
import numpy as np
def time_to_impact_labels(windup_active, impact, dashed, fps=60, horizon_s=1.0):
    n, H = len(impact), int(horizon_s * fps)
    nxt = np.full(n, np.inf); last = np.inf
    for i in range(n - 1, -1, -1):
        if impact[i]: last = i
        nxt[i] = last - i
    tti = np.where(nxt <= H, nxt / fps, np.nan)
    feint = np.zeros(n, bool); mask = windup_active.copy()
    edges = np.flatnonzero(np.diff(np.r_[0, windup_active.astype(int), 0]))
    for s, e in zip(edges[::2], edges[1::2]):            # each windup segment [s, e)
        if np.isnan(tti[s:e]).all():                       # nothing landed after this windup
            if dashed[s:e + 15].any(): mask[s:e] = False   # you dodged: unknown, skip it
            else: feint[s:e] = True                        # genuine feint
    return tti, feint, mask
n = 300; w = np.zeros(n, bool); imp = np.zeros(n, bool); d = np.zeros(n, bool)
w[10:30] = True; imp[31] = True
w[100:120] = True
w[200:220] = True; d[205:215] = True
tti, feint, mask = time_to_impact_labels(w, imp, d)
assert abs(tti[10] - 21/60) < 1e-9
assert feint[100:120].all() and not feint[10:30].any()
assert not feint[200:220].any() and not mask[200:220].any()
assert mask[10:30].all() and mask[100:120].all()
print("segment-level labeller passed: attack TTI", round(tti[10]*1000), "ms; feint frames", int(feint.sum()), "; dodged windup frames masked", int((w & ~mask).sum()))
