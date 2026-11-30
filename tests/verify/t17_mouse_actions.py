"""Test 17: how to output mouse movement. Synthetic 'player': when the enemy blade pulls back on the
left, the player either blocks left (fast mouse move left) or counter-swings right (fast move right),
50/50 -- a two-mode decision like real players make. Compare:
  MSE regression (predicts the average)  vs  discretised bins + classification (Pearce & Zhu style)
Metric: share of predicted moves that are 'real' (within 20% of an actual human move) and mean |dx|."""
import numpy as np
from sklearn.neural_network import MLPRegressor, MLPClassifier
rng = np.random.default_rng(0)
N = 20000
side = rng.choice([-1, 1], N)                       # where the enemy pull-back is
dist = rng.uniform(0.2, 1.0, N)
X = np.c_[side, dist, rng.normal(0, 1, (N, 4))]     # 2 useful + 4 noise features
mode = rng.choice([0, 1], N)                        # block vs counter, coin flip
dx = np.where(mode == 0, side * -60, side * 60) * (1.2 - dist) + rng.normal(0, 4, N)   # px per frame
tr, te = slice(0, 16000), slice(16000, None)

reg = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=300, random_state=0).fit(X[tr], dx[tr])
p_reg = reg.predict(X[te])

bins = np.r_[-np.inf, np.linspace(-70, 70, 21)[1:-1], np.inf]      # 20 bins like the CS:GO work
centres = np.linspace(-70, 70, 21); centres = (centres[:-1] + centres[1:]) / 2
y = np.digitize(dx, bins) - 1
clf = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=300, random_state=0).fit(X[tr], y[tr])
proba = clf.predict_proba(X[te])
p_cls = np.array([centres[rng.choice(clf.classes_, p=pr)] for pr in proba])   # sample a bin

def realistic(pred, Xt):
    s, d = Xt[:, 0], Xt[:, 1]
    modes = np.stack([s * -60 * (1.2 - d), s * 60 * (1.2 - d)], 1)
    err = np.min(np.abs(pred[:, None] - modes), 1) / np.abs(modes[:, 0])
    return (err < 0.2).mean()
for name, p in [("MSE regression", p_reg), ("20-bin classification (sampled)", p_cls)]:
    print(f"{name:34s} realistic moves: {realistic(p, X[te])*100:5.1f}%   mean |dx|: {np.abs(p).mean():5.1f} px/frame   (human mean |dx|: {np.abs(dx[te]).mean():.1f})")
