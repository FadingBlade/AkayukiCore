"""Test 12: same as t11 parry check, but the press fires at press_at exactly (precise timer) instead of
on the next 60 Hz act-loop iteration."""
import numpy as np
exec(open(__import__("pathlib").Path(__file__).with_name("t11_doc_code.py")).read().split("# ---- ParryScheduler exactly as in the doc ----")[1].split("ok = tot = 0")[0])
for mode in ("poll", "timer"):
    ok = tot = 0; rng = np.random.default_rng(1)
    for _ in range(3000):
        kind = "light" if rng.random() < 0.6 else "heavy"; windup = {"light": .32, "heavy": .56}[kind] + rng.normal(0, .04)
        ping = rng.choice([0.01, 0.04, 0.075, 0.11])
        ps = ParryScheduler(ping * 1e3, tti_fallback={"light": .32, "heavy": .56}); press = None
        for f in range(1, 60):
            now = f / 60 + 0.008; t_cap = f / 60
            probs = {"none": .05, "light": .05, "heavy": .05, "special": 0, "feint": .05}
            if f >= 2: probs[kind] = .8
            ev = ps.update(now, t_cap, probs, windup - t_cap, False)
            if mode == "timer" and ps.press_at is not None: press = ps.press_at; break
            if ev == "parry_down": press = now; break
        tot += 1; ok += press is not None and abs(press + 0.008 + ping - windup) <= 0.09
    print(f"{mode:5s}: {ok/tot*100:.1f}% parried in window")
