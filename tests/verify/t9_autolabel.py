"""Test 9: automatic time-to-impact labels from recorded events (no hand labelling).
An 'impact' is a frame where my HP drops OR a parry spark appears. For every frame inside an enemy
windup, the label is (frames until the next impact) / 60, capped at 1.0 s; frames with no impact
within 1 s get the label 'no impact' (feint). Unit-tested on a hand-made sequence."""
import numpy as np

def time_to_impact_labels(windup_active, impact, fps=60, horizon_s=1.0):
    n, H = len(impact), int(horizon_s * fps)
    nxt = np.full(n, np.inf); last = np.inf
    for i in range(n - 1, -1, -1):
        if impact[i]: last = i
        nxt[i] = last - i
    tti = np.where(nxt <= H, nxt / fps, np.nan)       # seconds; NaN = no impact within horizon
    is_attack = windup_active & ~np.isnan(tti)
    is_feint = windup_active & np.isnan(tti)
    return np.where(windup_active, tti, np.nan), is_attack, is_feint

w = np.zeros(200, bool); imp = np.zeros(200, bool)
w[10:30] = True; imp[31] = True           # real attack, hits 21 frames after windup start
w[100:120] = True                          # feint: no impact follows
tti, atk, feint = time_to_impact_labels(w, imp)
assert abs(tti[10] - 21/60) < 1e-9 and abs(tti[29] - 2/60) < 1e-9
assert atk[10:30].all() and not atk[100:120].any()
assert feint[100:120].all() and not feint[10:30].any()
print("auto-label test passed: time-to-impact at windup start =", round(tti[10]*1000), "ms; feint frames flagged:", int(feint.sum()))
