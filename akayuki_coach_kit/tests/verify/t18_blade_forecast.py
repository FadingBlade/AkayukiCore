"""Test 18: predicting the opponent's blade tip (synthetic swings shaped like the footage).
Each swing: idle sway -> pull-back (100-200 ms, toward the side the swing will come from) -> arc of
60-170 ms (measured from the footage, test 15) toward one of 5 zones. Tip positions get +-3 px noise.
Compares, at 60 and 120 fps:
  A) forecast tip 100 ms ahead: constant velocity vs a learned model on the last 8 tip positions
  B) early zone recognition: accuracy when the model has seen only the first k ms of the pull-back."""
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingClassifier
rng = np.random.default_rng(1)
ZONES = {0: (0, -90), 1: (0, -30), 2: (-60, -40), 3: (60, -40), 4: (0, 40)}   # head, torso, L arm, R arm, legs

def swing(fps):
    z = rng.integers(0, 5); tz = np.array(ZONES[z], float)
    pull_ms, arc_ms = rng.uniform(100, 200), rng.uniform(60, 170)
    start = rng.normal(0, 15, 2)
    back = -tz / np.linalg.norm(tz) * 80 + rng.normal(0, 10, 2)            # pull back opposite the target
    n0, n1, n2 = int(0.3 * fps), int(pull_ms / 1000 * fps), int(arc_ms / 1000 * fps) + 1
    idle = start + np.cumsum(rng.normal(0, 1.5, (n0, 2)), 0)
    s = np.linspace(0, 1, n1)[:, None]; ease = s * s * (3 - 2 * s)
    pull = idle[-1] + ease * (back - idle[-1])
    a = np.linspace(0, 1, n2)[:, None]
    ctrl = (pull[-1] + tz) / 2 + np.array([[-tz[1], tz[0]]]) * 0.5 / (np.linalg.norm(tz) + 1e-6) * 40
    arc = (1 - a) ** 2 * pull[-1] + 2 * (1 - a) * a * ctrl + a ** 2 * tz       # curved arc
    path = np.vstack([idle, pull, arc]) + rng.normal(0, 3, (n0 + n1 + n2, 2))
    return path, z, n0, n1

for fps in (60, 120):
    H, K = int(0.1 * fps), 8
    Xs, Ys, cv = [], [], []
    for _ in range(3000):
        p, z, n0, n1 = swing(fps)
        for t in range(K, len(p) - H):
            hist = p[t - K:t] - p[t - 1]
            Xs.append(hist.ravel()); Ys.append(p[t - 1 + H] - p[t - 1])
            v = p[t - 1] - p[t - 2]; cv.append(v * H)
    Xs, Ys, cv = map(np.array, (Xs, Ys, cv)); n = len(Xs); tr = int(n * 0.8)
    m = MLPRegressor(hidden_layer_sizes=(128, 128), max_iter=60, random_state=0).fit(Xs[:tr], Ys[:tr])
    e_cv = np.linalg.norm(cv[tr:] - Ys[tr:], axis=1); e_nn = np.linalg.norm(m.predict(Xs[tr:]) - Ys[tr:], axis=1)
    print(f"[{fps} fps] tip 100 ms ahead, median error: constant velocity {np.median(e_cv):5.1f} px | learned {np.median(e_nn):5.1f} px")

    # early zone recognition from the first k ms of the pull-back (+ last 100 ms of idle)
    for k_ms in (0, 33, 67, 100):
        Xz, Yz = [], []
        for _ in range(2500):
            p, z, n0, n1 = swing(fps)
            k = n0 + int(k_ms / 1000 * fps)
            w = p[k - int(0.1 * fps):k] - p[k - 1]
            idx = np.linspace(0, len(w) - 1, 6).astype(int)
            Xz.append(np.r_[w[idx].ravel(), p[k - 1]]); Yz.append(z)
        Xz, Yz = np.array(Xz), np.array(Yz)
        c = HistGradientBoostingClassifier(max_iter=200).fit(Xz[:2000], Yz[:2000])
        print(f"   zone known after {k_ms:3d} ms of pull-back: accuracy {c.score(Xz[2000:], Yz[2000:])*100:5.1f}% (chance 20%)")
