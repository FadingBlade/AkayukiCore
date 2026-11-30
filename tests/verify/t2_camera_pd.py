"""Test 2: camera controller on a simulated duel.
Model: yaw error in pixels; the controller sees the error 2 frames late (capture+detect),
mouse moves are integer pixels; the enemy strafes (sinusoid + sudden direction flips) with
detection noise of +-3 px. Compare P-only (int-truncated), P-only + accumulator, PD + deadzone + accumulator."""
import numpy as np

def simulate(kp, kd, accumulate, deadzone, seed=0, frames=6000, delay=2, noise=3.0):
    rng = np.random.default_rng(seed)
    t = np.arange(frames) / 60
    target = 180*np.sin(2*np.pi*0.35*t) + 60*np.sign(np.sin(2*np.pi*0.9*t))  # strafe + flicks
    cam = 0.0; acc = 0.0; prev = 0.0
    hist = [0.0]*delay
    errs, moves = [], 0
    for i in range(frames):
        true_err = target[i] - cam
        errs.append(true_err)
        hist.append(true_err + rng.normal(0, noise))
        seen = hist.pop(0)               # what the controller sees (late + noisy)
        e = 0.0 if abs(seen) < deadzone else seen
        u = kp*e + kd*(e - prev)
        prev = e
        u = max(-60, min(60, u))
        if accumulate:
            u += acc; m = int(u); acc = u - m
        else:
            m = int(u)
        if m: moves += 1
        cam += m
    errs = np.abs(np.array(errs[600:]))
    return errs.mean(), np.percentile(errs, 95), moves

cfgs = {
    "P only, kp=0.35, no accumulator": dict(kp=0.35, kd=0.0, accumulate=False, deadzone=0),
    "P only, kp=0.35, accumulator":    dict(kp=0.35, kd=0.0, accumulate=True,  deadzone=0),
    "P only, kp=0.60 (aggressive)":    dict(kp=0.60, kd=0.0, accumulate=True,  deadzone=0),
    "PD kp=0.45 kd=0.5, dz=4, acc":    dict(kp=0.45, kd=0.5, accumulate=True,  deadzone=4),
}
for name, c in cfgs.items():
    res = np.array([simulate(**c, seed=s) for s in range(5)]).mean(axis=0)
    print(f"{name:34s} mean |err|={res[0]:6.1f}px  p95={res[1]:6.1f}px  mouse events/s={res[2]/100:5.1f}")
