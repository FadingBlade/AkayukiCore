"""contacts.json + eye labels -> summary numbers + reports/parry_speed_theory.png"""
import json
import pathlib
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = pathlib.Path(sys.argv[1])
out_png = pathlib.Path(sys.argv[2])
d = json.loads((S / "contacts.json").read_text())
eye = json.loads((S / "eye.json").read_text())          # "session_frame": "clash"|"contact"|"fake"|"unclear"
cs = d["contacts"]
for c in cs:
    c["eye"] = eye.get(f"{c['session']}_{c['frame']}", "unchecked")

print("sessions:", len(d["summary"]), "frames:", sum(s["frames"] for s in d["summary"]),
      "candidates:", len(cs))
from collections import Counter
print("eye:", Counter(c["eye"] for c in cs))
real = [c for c in cs if c["eye"] in ("clash", "contact")]
print("real by outcome:", Counter(c["outcome"] for c in real))
print("real by version:", Counter(c["version"] for c in real))


def both(c):
    return c["own"] is not None and c["enemy"] is not None


rb = [c for c in real if both(c)]
print("real with both speeds:", len(rb))
rows = []
for c in rb:
    a, b = c["own"]["ang"], c["enemy"]["ang"]
    rows.append((c["session"], c["frame"], c["version"], c["outcome"], c["eye"], a, b,
                 min(a, b) / max(a, b) if max(a, b) > 0 else np.nan, c["own"]["n"], c["enemy"]["n"],
                 c["swing_to_contact"], c["dpoise_own"], c["dpoise_opp"]))
    print(f"  {c['session']} f{c['frame']} {c['version']} {c['eye']:8s} {c['outcome']:6s} own {a:5.1f} en {b:5.1f} rad/s "
          f"ratio {rows[-1][7]:.2f} (frames {c['own']['n']}/{c['enemy']['n']}) swing->contact {c['swing_to_contact']}")
for c in real:
    if not both(c):
        print(f"  (no speed pair) {c['session']} f{c['frame']} {c['eye']} {c['outcome']} own {c['own'] and round(c['own']['ang'],1)} en {c['enemy'] and round(c['enemy']['ang'],1)}")
st = [c["swing_to_contact"] for c in real if c["swing_to_contact"] is not None]
print("swing->contact measurable on", len(st), "real contacts:", st)
json.dump(rows, open(S / "real_rows.json", "w"))

# ---- plot: (a) both blades' turn rates, (b) crossing angle vs how far your blade turned after contact
from scipy.stats import spearmanr
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666"})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.6, 3.9), dpi=150)
sty = {"taken": ("#257de0", "o", "you were hit"), "dealt": ("#f47230", "s", "you landed a hit"),
       "none": ("#00b894", "^", "nobody hit")}
for oc, (col, mk, lab) in sty.items():
    pts = [(r[5], r[6]) for r in rows if r[3] == oc]
    if pts:
        x, y = zip(*pts)
        ax.scatter(x, y, s=46, c=col, marker=mk, edgecolors="white", linewidths=1.5, label=f"{lab} ({len(pts)})", zorder=3)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.8, 150); ax.set_ylim(0.8, 150)
ax.plot([0.8, 150], [0.8, 150], color="#999999", lw=1, ls="--", zorder=1)
ax.text(120, 80, "equal speed", color="#666666", ha="right", fontsize=7)
ax.set_xlabel("your blade, peak turn rate (rad/s)")
ax.set_ylabel("enemy blade, peak turn rate (rad/s)")
ax.set_title(f"(a) Speeds in the 5 frames before contact\n{len(rows)} of {len(real)} confirmed contacts", fontsize=9, loc="left")
ax.legend(frameon=False, fontsize=7, loc="upper left")
geo = [(c["geo"]["cross_deg"], abs(c["geo"]["own_post_turn"]), c["outcome"]) for c in real
       if c.get("geo") and "own_post_turn" in c["geo"]]
for oc, (col, mk, lab) in sty.items():
    pts = [(g[0], g[1]) for g in geo if g[2] == oc]
    if pts:
        x, y = zip(*pts)
        bx.scatter(x, y, s=46, c=col, marker=mk, edgecolors="white", linewidths=1.5, zorder=3)
rho, pv = spearmanr([g[0] for g in geo], [g[1] for g in geo])
print("cross angle vs |post turn|: n", len(geo), "rho", round(rho, 2), "p", round(pv, 2))
bx.set_xlim(-3, 93); bx.set_ylim(0, 3.2)
bx.set_xlabel("angle between the blades at contact (deg)")
bx.set_ylabel("your blade's turn in the next 4 frames (rad)")
bx.set_title(f"(b) Crossing angle vs knock-back\n{len(geo)} contacts, Spearman rho {rho:.2f} (p {pv:.2f})", fontsize=9, loc="left")
for a in (ax, bx):
    a.grid(color="#eeeeee", lw=0.8); a.set_axisbelow(True)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
fig.text(0.01, 0.01, "Your 11 recordings, 30 fps, YOLO sword finder; contacts confirmed by eye. "
         "(b) includes your own mouse movement.", fontsize=7, color="#666666")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(out_png)
print("plot", out_png)
