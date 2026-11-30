# REFERENCE CODE from docs/akayuki_design.md. Status: tested (t9c)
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
