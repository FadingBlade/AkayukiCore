"""Test 2b: camera controller sweep. Same simulated duel as t2 (2-frame delay, +-3 px noise,
strafe + flicks). Adds a velocity-lead (feed-forward) controller: estimate the enemy's screen velocity
from successive detections plus our own recent mouse moves, and aim at where it will be after the delay."""
import numpy as np

def simulate(kp, kd=0.0, lead=False, deadzone=0, ema=1.0, seed=0, frames=6000, delay=2, noise=3.0):
    rng = np.random.default_rng(seed)
    t = np.arange(frames) / 60
    target = 180*np.sin(2*np.pi*0.35*t) + 60*np.sign(np.sin(2*np.pi*0.9*t))
    cam = 0.0; acc = 0.0; prev_e = 0.0; v = 0.0
    hist = [(0.0, 0.0)] * delay      # (seen error, camera position at capture)
    moves_hist = [0] * (delay + 1)
    prev_tgt_est = None; errs = []
    for i in range(frames):
        errs.append(target[i] - cam)
        hist.append((target[i] - cam + rng.normal(0, noise), cam))
        seen, cam_at_cap = hist.pop(0)
        tgt_est = seen + cam_at_cap                       # absolute enemy position estimate
        if prev_tgt_est is not None:
            v = ema * (tgt_est - prev_tgt_est) + (1 - ema) * v
        prev_tgt_est = tgt_est
        e = tgt_est - cam                                 # error vs CURRENT camera (removes our own delayed moves)
        if lead:
            e = e + v * delay                             # where it will be when this move lands
        if abs(e) < deadzone: e = 0.0
        u = kp * e + kd * (e - prev_e); prev_e = e
        u = max(-60, min(60, u)) + acc; m = int(u); acc = u - m
        cam += m
    errs = np.abs(np.array(errs[600:]))
    return errs.mean(), np.percentile(errs, 50), np.percentile(errs, 95)

def P_naive(kp, seed):  # reference: the original P controller on the raw delayed error
    rng = np.random.default_rng(seed); t = np.arange(6000)/60
    target = 180*np.sin(2*np.pi*0.35*t) + 60*np.sign(np.sin(2*np.pi*0.9*t))
    cam = 0; hist = [0.0, 0.0]; errs = []; acc = 0.0
    for i in range(6000):
        errs.append(target[i]-cam); hist.append(target[i]-cam+rng.normal(0,3)); s = hist.pop(0)
        u = max(-60, min(60, kp*s)) + acc; m = int(u); acc = u-m; cam += m
    e = np.abs(np.array(errs[600:])); return e.mean(), np.percentile(e,50), np.percentile(e,95)

def avg(f): return np.array([f(s) for s in range(5)]).mean(0)
rows = [("P on raw delayed error, kp=0.35 (old)", avg(lambda s: P_naive(0.35, s)))]
for kp in (0.35, 0.5, 0.7, 0.9):
    rows.append((f"delay-aware P, kp={kp}", avg(lambda s, kp=kp: simulate(kp, seed=s))))
for kp in (0.5, 0.7, 0.9):
    for ema in (0.3, 0.5):
        rows.append((f"delay-aware P + velocity lead, kp={kp}, ema={ema}", avg(lambda s, kp=kp, ema=ema: simulate(kp, lead=True, ema=ema, deadzone=2, seed=s))))
for name, r in rows:
    print(f"{name:48s} mean={r[0]:5.1f}px  median={r[1]:5.1f}px  p95={r[2]:6.1f}px")
