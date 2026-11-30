"""Test 4: parry scheduling under latency (synthetic duel, not the real game).
Enemy attacks: light (windup 320 ms) or heavy (windup 560 ms), each with +-40 ms jitter, plus 20% feints
(windup that never lands). Parry succeeds if the parry press reaches the server within +-90 ms of impact.
Pipeline latency (capture->input) 8 ms, windup visible 1-2 frames after it starts, one-way ping varies.
Strategies:
  A  fixed delay after windup seen (tuned for 0 ping, one delay for all attacks)
  B  per-attack-type delay, no ping compensation
  C  time-to-impact estimate (per type, with +-40 ms model error) minus measured one-way ping + pipeline
Also counts false parries on feints (C uses a feint classifier with 70% recall)."""
import numpy as np
rng = np.random.default_rng(7)
WIN, PIPE, FRAME = 0.090, 0.008, 1/60
TYPES = {"light": 0.320, "heavy": 0.560}

def trial(strategy, ping, n=20000):
    ok = attempts = false_parry = feints = 0
    for _ in range(n):
        kind = "light" if rng.random() < 0.6 else "heavy"
        windup = TYPES[kind] + rng.normal(0, 0.040)
        feint = rng.random() < 0.2
        seen = rng.integers(1, 3) * FRAME + PIPE            # when the bot knows a windup started
        if strategy == "A":
            press = 0.400 - 0.0                                 # one delay, tuned at 0 ping
        elif strategy == "B":
            press = TYPES[kind] - 0.0
        elif strategy == "D":                                  # per-type delay + ping comp, 92% type accuracy
            guess = kind if rng.random() < 0.92 else ("heavy" if kind == "light" else "light")
            press = TYPES[guess] - ping - PIPE
        else:
            est = TYPES[kind] + rng.normal(0, 0.040)            # anticipation net estimate
            press = est - ping - PIPE
        press = max(press, seen)                                # cannot press before seeing it
        if strategy in ("C", "D") and feint and rng.random() < 0.7:
            feints += 1; continue                               # feint recognised -> no parry
        arrive = press + PIPE + ping                            # when the server sees the parry
        if feint:
            feints += 1; false_parry += 1; continue
        attempts += 1
        impact = windup                                         # server-side impact time
        ok += abs(arrive - impact) <= WIN
    return ok / attempts, false_parry / max(feints, 1)

print("one-way ping | A fixed | B per-type | C regress TTI+ping | D per-type+ping (92% type acc) | false parries on feints A / C,D")
for ping in (0.010, 0.040, 0.075, 0.110):
    a, fa = trial("A", ping); b, _ = trial("B", ping); c, fc = trial("C", ping); d, _ = trial("D", ping)
    print(f"   {ping*1e3:4.0f} ms   | {a*100:5.1f}%  |   {b*100:5.1f}%   |      {c*100:5.1f}%       |            {d*100:5.1f}%             |  {fa*100:.0f}% / {fc*100:.0f}%")
