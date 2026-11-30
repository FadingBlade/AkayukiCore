"""Test 5: does shifting labels by the human reaction time help a model trained on recorded play?
Synthetic recording: a 'windup' signal appears at random times; the human presses parry ~200 ms later
(reaction 180-240 ms) and holds 80 ms. A logistic-regression policy sees the last 12 frames of state.
We train with LAG=0 and LAG=12 frames and measure how close predicted presses are to the moment the
human actually reacted to (the windup + reaction delay) on held-out data."""
import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(3)
N = 60 * 60 * 20  # 20 min at 60 Hz
windup = np.zeros(N); press = np.zeros(N)
starts = np.sort(rng.choice(np.arange(100, N - 200), 1400, replace=False))
for s in starts:
    windup[s:s+20] = 1
    r = s + int(rng.uniform(0.18, 0.24) * 60)
    press[r:r+5] = 1
noise = rng.normal(0, 0.15, N)
state = np.stack([windup + noise, rng.normal(0, 1, N)], 1)   # windup feature + an irrelevant one

def windows(st, T=12):
    idx = np.arange(T, len(st))
    return np.stack([st[i-T:i].ravel() for i in idx]), idx

X, idx = windows(state)
split = int(0.75 * len(idx))   # session-style split: last 25% held out
for LAG in (0, 12):
    y = press[np.clip(idx - 1 + LAG, 0, N - 1)]   # action LAG frames after the last observed frame
    m = LogisticRegression(max_iter=500, class_weight="balanced").fit(X[:split], y[:split])
    p = m.predict_proba(X[split:])[:, 1]
    # timing: for each held-out windup, first frame the model fires vs. the windup start
    test_starts = starts[starts > idx[split] + 12]
    delays = []
    for s in test_starts:
        j0 = s - idx[0]
        seg = p[j0 - split: j0 - split + 30] if j0 - split >= 0 else None
        if seg is None or len(seg) < 30: continue
        fire = np.argmax(seg > 0.5) if (seg > 0.5).any() else None
        if fire is not None: delays.append(fire)
    delays = np.array(delays) / 60 * 1000
    print(f"LAG={LAG:2d}: model fires median {np.median(delays):5.0f} ms after windup onset "
          f"(the bot then adds its own 8 ms; a human-imitating LAG=0 model re-adds the human's ~210 ms)")
