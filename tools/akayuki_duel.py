#!/usr/bin/env python3
"""
AKAYUKI Duel model - the sword-fighting brain (PyTorch, trains on CUDA).

It learns from the last 2 seconds of the fight, tick by tick (4 per second):
    * what the vision saw: your blade, the enemy blade, threat arrows, hits, clashes
    * what you did: keys held and how the cursor (= your sword) moved
and learns three things at once:
    1. OUTCOMES   for any sword move you could make next: the chance it leads to a landed
                  impact, a parry, or you getting hit, in the next 1.5 s
    2. ENEMY      how the enemy blade moves next (their swing patterns), so it can warn you
    3. STYLE      how YOU move the sword in the moments that went well

    python tools/akayuki_duel.py train        train on data/sessions/*.npz that have vision data
    python tools/akayuki_duel.py info         what the saved model knows

The coach imports this file; you normally don't run it by hand.
"""
import math
import pathlib
import sys
import time

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as e:
    print(f"Missing package ({e}). Run: pip install torch numpy")
    sys.exit(1)

import akayuki_vision as V

HERE = pathlib.Path(__file__).resolve().parent
import akayuki_paths as P  # noqa: E402  (every file location; see akayuki_paths.py)

DATA_DIR = P.SESSIONS
# Which sword model (10 Dec 2026, reports/parry_speed_theory.md):
#   "v1"  models/duel.pt, trained with the coach's parry labels. Those came from clash readings that
#         were mostly misreads: of 151 parry ticks in the 5 sessions with video, 7 lie within 1 s of a
#         blade contact confirmed by eye.
#   "v2"  models/duel_v2/duel.pt, the same network. The parry column is still trained, but only as a
#         hidden helper ("blades read as close"): it is never shown as a parry chance, never in the
#         advice score, and style is learned from landed hits only (advise() gives parry_learned
#         False). Dropping the column entirely ranked hits taken worse on the held-out session
#         (AUC 0.629 vs 0.675, 5 seeds; bench/duel_v2_compare.py "v2drop").
# Set with the AKAYUKI_DUEL env var (v1 / v2). Default v2 (user's choice, 10 Dec 2026), except with a
# model pack in use: a pack's sword model was trained the v1 way, so it stays v1 unless the env var says v2.
import os  # noqa: E402
DUEL_VERSION = os.environ.get("AKAYUKI_DUEL", "v1" if P.PACK_DIR is not None else "v2").strip().lower()
if DUEL_VERSION not in ("v1", "v2"):
    DUEL_VERSION = "v2"
DUEL_PATH = P.DUEL_NET if DUEL_VERSION == "v1" else P.MODELS / "duel_v2" / "duel.pt"
PARRY_LABELS = DUEL_VERSION == "v1"     # the parry outcome is a real output (v1) or not (v2)
PARRY_AUX = DUEL_VERSION == "v2"        # v2: train the column as a hidden helper, never shown or scored
PARRY_LEARNED = PARRY_LABELS            # set from the loaded checkpoint
GATE_TOL = 0.01           # train(gate=True): the new held-out loss may be this share worse than the old
LAST_GATE = None          # what the last gated train() decided (night school's report)
DEV = P.torch_device()

SEQ = 8                 # ticks of history (2 s)
AHEAD = 6               # outcomes counted over the next 6 ticks (1.5 s)
NK = 12                 # keys, same order as the coach's KEYS
CUR_DIM = 7             # cursor: x, y, dx, dy, seen, peak speed, mean speed (scaled)
IN_DIM = V.VIS_DIM + NK + CUR_DIM
ACT_DIM = NK + 3        # next action: keys + cursor move (dx, dy) + speed
OUTC = ["impact", "parry", "hit"]
EN_COLS = ["en_seen", "en_x", "en_y", "en_sin", "en_cos", "en_speed_peak", "en_tip_x", "en_tip_y"]
EN_IDX = [V.VI[c] for c in EN_COLS]
EN_TRACKED = 6          # EN_COLS from here on need the blade tracker (sessions from 25/11 on)

# sword moves the coach compares: 8 directions + hold still, at 2 speeds
DIRS = [("hold still", 0, 0), ("up", 0, -1), ("up-right", 1, -1), ("right", 1, 0),
        ("down-right", 1, 1), ("down", 0, 1), ("down-left", -1, 1), ("left", -1, 0),
        ("up-left", -1, -1)]
SPEEDS = [("slow", 0.6), ("fast", 2.0)]          # screen-widths / s


def cursor_feat(m):
    """coach cursor rows [n, 8] -> [n, 7] scaled network input"""
    m = np.asarray(m, np.float32)
    out = np.zeros((len(m), CUR_DIM), np.float32)
    if m.ndim != 2 or m.shape[1] < 8:
        return out
    seen = m[:, 5] > 0.5
    out[:, 0] = np.where(seen, m[:, 0], 0.5)
    out[:, 1] = np.where(seen, m[:, 1], 0.5)
    out[:, 2] = np.clip(m[:, 2] * 10, -1, 1)
    out[:, 3] = np.clip(m[:, 3] * 10, -1, 1)
    out[:, 4] = m[:, 5]
    out[:, 5] = np.clip(m[:, 6] / 3, 0, 2)
    out[:, 6] = np.clip(m[:, 7] / 3, 0, 2)
    return out


def vis_feat(v):
    """scale the raw vision rows so every column is roughly 0..1"""
    v = np.asarray(v, np.float32).copy()
    for c in ("own_turn_mean", "own_turn_peak", "en_turn_peak"):
        v[:, V.VI[c]] = np.clip(v[:, V.VI[c]] / 20.0, 0, 2)
    for c in ("own_tip_speed", "en_speed_peak"):
        v[:, V.VI[c]] = np.clip(v[:, V.VI[c]] / 3.0, 0, 2)
    v[:, V.VI["thr_count"]] = np.clip(v[:, V.VI["thr_count"]] / 4.0, 0, 1)
    for c in ("en_tip_vx", "en_tip_vy"):
        v[:, V.VI[c]] = np.clip(v[:, V.VI[c]] / 3.0, -2, 2)
    v[:, V.VI["en_count"]] = np.clip(v[:, V.VI["en_count"]] / 3.0, 0, 1)
    v[:, V.VI["en_track_age"]] = np.clip(v[:, V.VI["en_track_age"]] / 5.0, 0, 2)
    return v


def action_vec(keys, mv_dx, mv_dy, speed):
    return np.concatenate([keys, [np.clip(mv_dx * 10, -1, 1), np.clip(mv_dy * 10, -1, 1),
                                  min(speed / 3, 2)]]).astype(np.float32)


class DuelNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(IN_DIM, 96), nn.ReLU())
        self.gru = nn.GRU(96, 128, batch_first=True)
        self.q = nn.Sequential(nn.Linear(128 + ACT_DIM, 128), nn.ReLU(), nn.Dropout(0.2),
                               nn.Linear(128, len(OUTC)))          # outcome logits
        self.enemy = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, len(EN_IDX)))
        self.style = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 3))

    def state(self, seq):                    # seq [B, SEQ, IN_DIM]
        _, h = self.gru(self.inp(seq))
        return h[-1]

    def forward(self, seq, act):
        h = self.state(seq)
        return self.q(torch.cat([h, act], 1)), self.enemy(h), self.style(h)


# ------------------------------------------------------------------------- data
def session_arrays(d):
    """One npz -> (x [n, IN_DIM], act_next [n, ACT_DIM], events [n, 3]) or None."""
    if "vision" not in d.files or "mouse" not in d.files:
        return None
    vis, acts, mouse = d["vision"], d["actions"], d["mouse"]
    n = len(acts)
    if len(vis) != n or len(mouse) != n or acts.shape[1] != NK or n < SEQ + AHEAD + 2:
        return None
    vis = V.upgrade_rows(vis)          # 32-column sessions get the new tracking columns as 0
    if vis is None:                    # the 30-column version (wrong labels): skipped
        return None
    x = np.concatenate([vis_feat(vis), acts.astype(np.float32), cursor_feat(mouse)], 1)
    cf = cursor_feat(mouse)
    act = np.concatenate([acts.astype(np.float32), cf[:, 2:4], cf[:, 6:7]], 1)
    if "events" in d.files and len(d["events"]) == n:
        ev = d["events"].astype(np.float32)
    else:                                    # older vision sessions: rebuild from y + vision
        ev = np.zeros((n, 3), np.float32)
        ev[:, 2] = vis[:, V.VI["hit"]] > 0.25
    return x, act, ev


def windows(x, act, ev):
    """Every tick t with SEQ ticks of history -> (seq, action at t+1, labels, enemy target,
    style target)."""
    n = len(x)
    idx = np.arange(SEQ - 1, n - AHEAD - 1)
    seq = np.stack([x[i - SEQ + 1:i + 1] for i in idx])
    a = act[idx + 1]
    lab = np.stack([ev[i + 1:i + 1 + AHEAD].max(0) for i in idx])
    en = x[idx + 1][:, EN_IDX]
    sty = act[idx + 1][:, NK:NK + 3]
    # which enemy targets are real: position only where an enemy blade was seen, the tip
    # only where the tracker followed it (older sessions have no tip)
    seen = (en[:, 0:1] > 0).astype(np.float32)
    tracked = (x[idx + 1][:, V.VI["en_count"]:V.VI["en_count"] + 1] > 0).astype(np.float32) * seen
    en_m = np.concatenate([np.ones_like(seen), np.repeat(seen, EN_TRACKED - 1, 1),
                           np.repeat(tracked, len(EN_IDX) - EN_TRACKED, 1)], 1)
    return seq, a, lab, en, sty, en_m


def load_sessions(val_frac=0.0):
    """-> (train windows, held-out windows or None, sessions used). With val_frac > 0 the last
    val_frac of every session (after a SEQ + AHEAD gap, so no window or label spans both) is held
    out to pick the best epoch."""
    parts = [[] for _ in range(6)]
    vparts = [[] for _ in range(6)]
    files = sorted(DATA_DIR.glob("session_*.npz")) if DATA_DIR.exists() else []
    used = 0
    for p in files:
        try:
            d = np.load(p)
            arr = session_arrays(d)
        except Exception:
            continue
        if arr is None:
            continue
        used += 1
        ws = windows(*arr)
        n = len(ws[0])
        cut = int(n * (1 - val_frac)) if val_frac > 0 and n >= 120 else n
        for i, w in enumerate(ws):
            parts[i].append(w[:max(cut - SEQ - AHEAD, 0)] if cut < n else w)
            if cut < n:
                vparts[i].append(w[cut:])
    if not used:
        return None, None, 0
    va = tuple(np.concatenate(p) for p in vparts) if vparts[0] else None
    return tuple(np.concatenate(p) for p in parts), va, used


# ------------------------------------------------------------------------ train
VAL_FRAC = 0.1          # end of every session held out to pick the best epoch (0 = old behaviour)
PATIENCE = 8            # stop after this many epochs without a better held-out loss (0 = never)


def train(epochs=20, post=print, val_frac=None, patience=None, log=None, fresh=False, gate=False, seed=None):
    """log: a list that gets one dict per epoch (seconds, train and held-out losses) for the epoch
    sweep (tools/akayuki_epochs.py). fresh: don't start from the saved model. gate (night school): keep
    the saved model unless the new one's held-out loss is at most GATE_TOL worse (off by default).
    seed: fix the random start (model comparisons). PARRY_LABELS (DUEL_VERSION) decides whether the
    parry outcome is trained."""
    global DUEL_PATH, LAST_GATE
    LAST_GATE = None
    val_frac = VAL_FRAC if val_frac is None else val_frac
    patience = PATIENCE if patience is None else patience
    data, vdata, used = load_sessions(val_frac)
    if data is None or len(data[0]) < 200:
        post("[duel] not enough sessions with vision data yet (need about a minute of play "
             "recorded with the new coach)")
        return None
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)
    seq, a, lab, en, sty, en_m = (torch.from_numpy(z) for z in data)
    n = len(seq)
    # outcome columns that are trained: v2 keeps parry only as a hidden helper (PARRY_AUX)
    colw = torch.tensor([1.0, 1.0 if PARRY_LABELS or PARRY_AUX else 0.0, 1.0], device=DEV)
    sty_parry = 1.0 if PARRY_LABELS else 0.0        # parry counts as "went well" for style only in v1
    rate = lab.mean(0).clamp(min=1e-3)
    pw = ((1 - rate) / rate).sqrt().clamp(1, 20).to(DEV)
    post(f"[duel] training the sword model on {n} moments from {used} sessions on {DEV} "
         f"(impacts {int(lab[:, 0].sum())}, parries {int(lab[:, 1].sum())}, "
         f"hits taken {int(lab[:, 2].sum())} in the windows)"
         + ("" if PARRY_LABELS else "; parry labels left out (sword model v2)"))
    net = DuelNet().to(DEV)
    loaded = False
    if DUEL_PATH.exists() and not fresh:
        try:
            ck = torch.load(DUEL_PATH, map_location="cpu")
            if ck.get("vis_dim", 30) == V.VIS_DIM:
                net.load_state_dict(ck["state"])
                loaded = True
        except Exception:
            pass
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    seq_d, a_d, lab_d, en_d, sty_d, enm_d = (z.to(DEV) for z in (seq, a, lab, en, sty, en_m))
    # style is learned from moments that ended well (impact or parry, no hit)
    good = ((lab_d[:, 0] + lab_d[:, 1] * sty_parry) > 0) & (lab_d[:, 2] == 0)
    w_sty = torch.where(good, 2.0, 0.3)
    amp = DEV == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)     # FP16 training with loss scaling
    if vdata is not None and len(vdata[0]) >= 50:
        v_d = tuple(torch.from_numpy(z).to(DEV) for z in vdata)
        v_good = ((v_d[2][:, 0] + v_d[2][:, 1] * sty_parry) > 0) & (v_d[2][:, 2] == 0)
        v_wsty = torch.where(v_good, 2.0, 0.3)
    else:
        v_d = None

    @torch.no_grad()
    def val_loss():
        """held-out loss, same terms and weights as training -> (total, outcomes, enemy, style)"""
        net.eval()
        s, m_sum, nv = torch.zeros(3, device=DEV), torch.zeros((), device=DEV), len(v_d[0])
        for b in range(0, nv, 1024):
            sl = slice(b, b + 1024)
            q, e, st = (o.float() for o in net(v_d[0][sl], v_d[1][sl]))
            m = v_d[5][sl]
            s += torch.stack([(F.binary_cross_entropy_with_logits(q, v_d[2][sl], pos_weight=pw,
                                                                  reduction="none") * colw).sum() / colw.sum(),
                              (F.smooth_l1_loss(e, v_d[3][sl], reduction="none") * m).sum(),
                              (F.smooth_l1_loss(st, v_d[4][sl], reduction="none").mean(1)
                               * v_wsty[sl]).sum()])
            m_sum += m.sum()
        oq, oe, osty = (s[0] / nv).item(), (s[1] / m_sum.clamp(min=1)).item(), (s[2] / nv).item()
        return oq + 2 * oe + osty, oq, oe, osty

    old_v = old_state = None
    if gate and loaded and v_d is not None:            # the saved model, scored before any training
        old_v = val_loss()
        old_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
    if v_d is not None:
        post(f"[duel] holding out {len(v_d[0])} moments (end of each session) to pick the best epoch")
    last = None
    best, since = None, 0
    for ep in range(epochs):
        t_ep = time.perf_counter()
        net.train()
        perm = torch.randperm(n, device=DEV)
        tot = np.zeros(3)
        cnt = 0
        for b in range(0, n, 256):
            i = perm[b:b + 256]
            if len(i) < 4:
                continue
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                q, e, s = net(seq_d[i], a_d[i])
            q, e, s = q.float(), e.float(), s.float()
            l_q = (F.binary_cross_entropy_with_logits(q, lab_d[i], pos_weight=pw, reduction="none")
                   * colw).sum() / (len(i) * colw.sum())
            m = enm_d[i]                                  # only targets that were really seen
            l_e = (F.smooth_l1_loss(e, en_d[i], reduction="none") * m).sum() / m.sum().clamp(min=1)
            l_s = (F.smooth_l1_loss(s, sty_d[i], reduction="none").mean(1) * w_sty[i]).mean()
            loss = l_q + 2 * l_e + l_s
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += [l_q.item(), l_e.item(), l_s.item()]
            cnt += 1
        last = tot / max(cnt, 1)
        v = val_loss() if v_d is not None else None
        if log is not None:
            log.append({"epoch": ep + 1, "seconds": time.perf_counter() - t_ep,
                        "train": float(last.sum()), "val": None if v is None else v[0],
                        "val_parts": None if v is None else v[1:]})
        if v is not None and (best is None or v[0] < best[0]):
            best = (v[0], ep, {k: t.detach().clone() for k, t in net.state_dict().items()}, v)
            since = 0
        elif v is not None:
            since += 1
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            post(f"[duel] epoch {ep + 1}/{epochs}  outcomes {last[0]:.3f}  enemy {last[1]:.4f}  "
                 f"style {last[2]:.4f}" + ("" if v is None else f"  held-out {v[0]:.4f}"))
        if patience and since >= patience:
            post(f"[duel] stopping at epoch {ep + 1}: no better held-out loss for {patience} epochs")
            break
    if best is not None:
        net.load_state_dict(best[2])
        post(f"[duel] kept epoch {best[1] + 1} (best on held-out play: outcomes {best[3][1]:.3f}, "
             f"enemy {best[3][2]:.4f}, style {best[3][3]:.4f})")
    if old_v is not None and best is not None:
        keep_old = best[3][0] > old_v[0] + GATE_TOL * abs(old_v[0])
        LAST_GATE = (f"sword model: {'kept the old model' if keep_old else 'installed'} (held-out loss "
                     f"new {best[3][0]:.4f} vs old {old_v[0]:.4f}, {len(v_d[0])} moments)")
        post(f"[duel] {LAST_GATE}")
        if keep_old:
            net.load_state_dict(old_state)
            net.eval()
            return net
    net.eval()
    n_imp = int(sum(int(np.load(p)["events"][:, 0].sum()) for p in sorted(DATA_DIR.glob("session_*.npz"))
                    if "events" in np.load(p).files))
    n_tracked = int(en_m[:, EN_TRACKED].sum())       # moments with a tracked enemy tip to learn from
    DUEL_PATH = P.save_path(DUEL_PATH)                # a shipped model pack stays as shipped
    DUEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = DUEL_PATH.with_name(DUEL_PATH.name + ".saving")   # a reboot mid-save leaves the old file whole
    torch.save({"state": net.state_dict(), "n": n, "n_impact": n_imp, "vis_dim": V.VIS_DIM,
                "n_tracked": n_tracked, "version": 3, "duel_version": DUEL_VERSION,
                "parry_learned": bool(PARRY_LABELS)}, tmp)
    tmp.replace(DUEL_PATH)
    global TIP_LEARNED, PARRY_LEARNED
    TIP_LEARNED = n_tracked >= MIN_TRACKED
    PARRY_LEARNED = bool(PARRY_LABELS)
    post(f"[duel] enemy swing prediction: {n_tracked} tracked moments"
         + ("" if TIP_LEARNED else f" (used from {MIN_TRACKED}; until then the tracker's own guess is used)"))
    post(f"[duel] sword model saved ({DUEL_PATH.name})")
    return net


# the sword model's advice is only shown once it has seen enough to be worth listening to
READY_MOMENTS = 2000
READY_IMPACTS = 30


def ready():
    """-> (ok, note): whether the saved model has enough data behind it to advise you."""
    if not DUEL_PATH.exists():
        return False, "not trained yet"
    try:
        ck = torch.load(DUEL_PATH, map_location="cpu")
    except Exception:
        return False, "could not read duel.pt"
    if ck.get("vis_dim") != V.VIS_DIM:
        return False, "trained on an older vision version; play a session to retrain"
    n, imp = ck.get("n", 0), ck.get("n_impact", 0)
    if n < READY_MOMENTS or imp < READY_IMPACTS:
        return False, (f"learning ({n}/{READY_MOMENTS} moments, {imp}/{READY_IMPACTS} landed hits); "
                       "advice appears once it has enough")
    return True, f"ready ({n} moments, {imp} landed hits)"


MIN_TRACKED = 500       # tracked enemy-tip moments before the learned swing prediction is used
TIP_LEARNED = False


def load():
    global TIP_LEARNED, PARRY_LEARNED
    if not DUEL_PATH.exists():
        return None
    try:
        ck = torch.load(DUEL_PATH, map_location="cpu")
        if ck.get("vis_dim", 30) != V.VIS_DIM:
            return None
        TIP_LEARNED = ck.get("n_tracked", 0) >= MIN_TRACKED
        PARRY_LEARNED = bool(ck.get("parry_learned", True))
        net = DuelNet()
        net.load_state_dict(ck["state"])
        return net.to(DEV).eval()
    except Exception:
        return None


# ----------------------------------------------------------------------- advice
def candidates(keys_now):
    """(name, action vector) for every sword move compared; keys stay as they are"""
    out = []
    for dname, dx, dy in DIRS:
        for sname, sp in (SPEEDS if dx or dy else [("", 0.0)]):
            norm = math.hypot(dx, dy) or 1.0
            step = sp * 0.25 * 0.35                       # rough net move in one tick
            mv = (dx / norm * step, dy / norm * step)
            name = "hold the sword still" if not (dx or dy) else f"swing {dname} {sname}"
            out.append((name, action_vec(keys_now, mv[0], mv[1], sp)))
    return out


@torch.no_grad()
def advise(net, hist_x, keys_now):
    """hist_x: [SEQ, IN_DIM] latest ticks. -> dict with the best sword move, outcome odds,
    and the predicted next enemy blade."""
    # wherever the model lives (GPU / CPU PyTorch, or the ONNX stand-in on the laptop)
    dev = next(net.parameters()).device if isinstance(net, nn.Module) else getattr(net, "device", "cpu")
    seq = torch.from_numpy(np.asarray(hist_x, np.float32)[None]).to(dev)
    cands = candidates(np.asarray(keys_now, np.float32))
    A = torch.from_numpy(np.stack([c[1] for c in cands])).to(dev)
    with torch.autocast("cuda", dtype=torch.float16, enabled=str(dev).startswith("cuda")):
        h = net.state(seq)
        p = torch.sigmoid(net.q(torch.cat([h.expand(len(cands), -1), A.to(h.dtype)], 1))).float().cpu().numpy()
    # v2 has no trained parry outcome: its parry output is left out of the score
    score = p[:, 0] + (0.8 * p[:, 1] if PARRY_LEARNED else 0.0) - 1.5 * p[:, 2]
    bi = int(score.argmax())
    with torch.autocast("cuda", dtype=torch.float16, enabled=str(dev).startswith("cuda")):
        en = net.enemy(h)[0].float().cpu().numpy()
        sty = net.style(h)[0].float().cpu().numpy()
    return {"best": cands[bi][0], "p_impact": float(p[bi, 0]),
            "p_parry": float(p[bi, 1]) if PARRY_LEARNED else 0.0, "parry_learned": PARRY_LEARNED,
            "p_hit": float(p[bi, 2]), "score": float(score[bi]),
            "still_hit": float(p[0, 2]),
            # the tip is only passed on once it has been learned from tracked sessions
            "enemy_next": {c: float(v) for k, (c, v) in enumerate(zip(EN_COLS, en))
                           if k < EN_TRACKED or TIP_LEARNED},
            "style_move": (float(sty[0]), float(sty[1])), "style_speed": float(sty[2]) * 3}


def build_x(vis_row, keys, mouse_row):
    return np.concatenate([vis_feat(np.asarray(vis_row)[None])[0], np.asarray(keys, np.float32),
                           cursor_feat(np.asarray(mouse_row)[None])[0]]).astype(np.float32)


# ---------------------------------------------------------------------- insights
def sword_insights(vis, events):
    """Plain-language coaching from one session's vision rows and (tick, mark, why) events."""
    if vis is None or len(vis) < 20:
        return []
    v = np.asarray(vis)
    out = []
    seen = v[:, V.VI["own_seen"]] > 0.3
    if seen.mean() < 0.05:
        return ["Your blade was hardly ever visible (is it drawn? E / X draws it)."]
    turn = v[seen, V.VI["own_turn_peak"]]
    out.append(f"Your blade was out {seen.mean() * 100:.0f}% of the time; peak turn speed "
               f"averaged {turn.mean():.1f} rad/s (fastest {turn.max():.1f}).")
    en_seen = v[:, V.VI["en_seen"]] > 0.3
    if en_seen.sum() >= 10:
        es = v[en_seen, V.VI["en_turn_peak"]]
        out.append(f"Enemy blades turned at {es.mean():.1f} rad/s on average. "
                   + ("You swing faster than they do." if turn.mean() > es.mean() * 1.15 else
                      "They swing faster than you: commit to your swings, half-swings lose."
                      if es.mean() > turn.mean() * 1.15 else "Your speed matches theirs."))
    clash = int((v[:, V.VI["clash"]] > 0.5).sum())
    hits = int(sum(1 for e in events if e[2] == "took a hit"))
    parries = int(sum(1 for e in events if e[2] == "parry"))
    landed = {k: sum(1 for e in events if e[2] == f"landed: {k}") for k in ("wound", "sever", "kill")}
    out.append(f"From the kill feed: {landed['kill']} kills, {landed['sever']} limbs severed, "
               f"{landed['wound']} wounds. {clash} blade clashes, {parries} clean parries, "
               f"{hits} hits taken that you survived.")
    swings = V.swing_ticks(v)
    if len(swings) >= 5:
        good = [e[0] for e in events if e[1] > 0 and e[2] != "parry"]
        hit_sw = sum(1 for s in swings if any(s <= t <= s + 6 for t in good))
        out.append(f"{hit_sw} of {len(swings)} sword swings (fast blade turns) landed something "
                   "within 1.5 s.")
    deaths = [e[0] for e in events if e[1] < 0 and e[2] == "death screen"]
    behind = 0
    for d in deaths:
        lo = max(0, d - 12)
        thr = v[lo:d + 1, V.VI["thr_3"]:V.VI["thr_5"] + 1]
        behind += bool(len(thr) and thr.max() > 0.2)
    if deaths:
        out.append(f"Before {behind} of {len(deaths)} deaths a red arrow showed an enemy "
                   "BEHIND you. When an arrow lights up behind you, dash sideways or turn "
                   "to face it before you commit to the duel in front.")
    multi = (v[:, V.VI["thr_count"]] >= 2).mean()
    if multi > 0.1:
        out.append(f"Two or more enemies were locked on to you {multi * 100:.0f}% of the time. "
                   "Fight with your back to open space so they all stay in front of you.")
    return out


# ---------------------------------------------------------------------- exchanges
KEY_NAMES = ["w", "a", "s", "d", "space", "shift", "e", "q", "r", "f", "mouse_left", "mouse_right"]
KI = {k: i for i, k in enumerate(KEY_NAMES)}
WIN_KINDS = ("landed: wound", "landed: sever", "landed: kill", "impact flash")
LOSE_KINDS = ("took a hit", "death screen")
MIN_CASES = 5           # a pattern needs this many exchanges before the coach talks about it


def _did(acts, vis, lo, hi):
    """What you did in ticks lo..hi (one label, most decisive first)"""
    a = acts[lo:hi]
    if not len(a):
        return "nothing"
    on = a > 0.5
    swing = vis is not None and (vis[lo:hi, V.VI["own_turn_peak"]] > V.SWING_TURN).any()
    if on[:, KI["f"]].any():
        return "kick"
    if on[:, KI["mouse_left"]].any() or swing:
        return "attack"
    if on[:, KI["shift"]].any():
        return "dash"
    if on[:, KI["space"]].any():
        return "jump"
    if on[:, KI["s"]].any():
        return "back off"
    return "hold / wait"


def exchanges(acts, vis, events):
    """Split one session into sword exchanges: runs of ticks where you're in a duel (enemy
    blade close to yours, or something happening), joined across gaps up to 1 s.
    -> [{"start", "end", "opening", "result", "parries": [(tick, response, result)]}]"""
    n = len(acts)
    ev_at = {}
    for i, k in events:
        ev_at.setdefault(i, []).append(k)
    engaged = np.zeros(n, bool)
    if vis is not None:
        engaged |= (vis[:, V.VI["en_seen"]] > 0.3) & (vis[:, V.VI["blade_gap"]] < 0.15)
        engaged |= vis[:, V.VI["clash"]] > 0.5
    for i in ev_at:
        if 0 <= i < n:
            engaged[i] = True
    out, i = [], 0
    while i < n:
        if not engaged[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and (engaged[j + 1] or engaged[j + 1:j + 5].any()):
            j += 1
        if j - i >= 1:
            out.append((i, j))
        i = j + 1

    def result(lo, hi):
        for t in range(lo, min(n, hi + 1)):
            ks = ev_at.get(t, [])
            if any(k in LOSE_KINDS for k in ks):
                return "lost"
            if any(k in WIN_KINDS for k in ks):
                return "won"
        return "even"
    res = []
    for lo, hi in out:
        ex = {"start": lo, "end": hi, "opening": _did(acts, vis, lo, lo + 2),
              "result": result(lo, hi + 2), "parries": []}
        for t in range(lo, hi + 1):
            if "parry" in ev_at.get(t, []):
                ex["parries"].append((t, _did(acts, vis, t + 1, t + 5), result(t + 1, t + 9)))
        res.append(ex)
    return res


def exchange_insights(sessions, want_best=False):
    """sessions: [(acts [n, 12], vis rows or None, [(tick, kind)])] -> plain-language lines
    about which openings and which answers to a parry actually win, across all sessions.
    want_best: also return the opening that wins most (or None) -> (lines, best)"""
    lines, best = _exchange_insights(sessions)
    return (lines, best) if want_best else lines


def _exchange_insights(sessions):
    open_stats, after = {}, {}
    total = 0
    for acts, vis, events in sessions:
        vis = V.upgrade_rows(vis) if vis is not None else None
        if vis is not None and len(vis) != len(acts):
            vis = None
        for ex in exchanges(np.asarray(acts), vis, events):
            total += 1
            s = open_stats.setdefault(ex["opening"], {"won": 0, "lost": 0, "even": 0})
            s[ex["result"]] += 1
            for _, resp, r in ex["parries"]:
                a = after.setdefault(resp, {"won": 0, "lost": 0, "even": 0})
                a[r] += 1
    lines, best_open = [], None
    if total < MIN_CASES:
        return [f"Only {total} sword exchanges recorded so far; exchange stats start at {MIN_CASES}."], None

    def rate(s):
        n = sum(s.values())
        return s["won"] / n, s["lost"] / n, n
    lines.append(f"{total} sword exchanges found across your sessions.")
    ok = {k: rate(v) for k, v in open_stats.items() if sum(v.values()) >= MIN_CASES}
    if len(ok) >= 2:
        common = max(ok, key=lambda k: ok[k][2])
        best = max(ok, key=lambda k: ok[k][0] - ok[k][1])
        cw, cl, cn = ok[common]
        lines.append(f"You open most exchanges with **{common}** ({cn}x): won {cw * 100:.0f}%, "
                     f"got hit first {cl * 100:.0f}%.")
        if best != common:
            bw, bl, bn = ok[best]
            if (bw - bl) - (cw - cl) >= 0.10:           # clearly better, not noise
                best_open = best
                lines.append(f"Opening with **{best}** went better: won {bw * 100:.0f}%, got hit "
                             f"first {bl * 100:.0f}% ({bn}x). Try it more.")
    elif ok:
        k = next(iter(ok))
        lines.append(f"Openings: {k} {ok[k][2]}x (won {ok[k][0] * 100:.0f}%). Not enough variety "
                     "yet to compare.")
    ap = {k: rate(v) for k, v in after.items() if sum(v.values()) >= MIN_CASES}
    n_par = sum(sum(v.values()) for v in after.values())
    if len(ap) >= 2:
        common = max(ap, key=lambda k: ap[k][2])
        best = max(ap, key=lambda k: ap[k][0] - ap[k][1])
        cw, cl, cn = ap[common]
        lines.append(f"After a parry you usually **{common}** ({cn} of {n_par}): won "
                     f"{cw * 100:.0f}% of those exchanges, got hit {cl * 100:.0f}%.")
        bw, bl, bn = ap[best]
        if best != common and (bw - bl) - (cw - cl) >= 0.10:     # clearly better, not noise
            ratio = (bw / cw) if cw > 0 else None
            lines.append(f"When you **{best}** after a parry you won {bw * 100:.0f}% ({bn}x)"
                         + (f", {ratio:.1f}x as often" if ratio and ratio >= 1.2 else "")
                         + ". That's the answer to drill.")
        else:
            lines.append("No other answer to a parry did clearly better yet: keep that one.")
    elif n_par:
        lines.append(f"{n_par} parries so far; answers to a parry are compared once each has "
                     f"{MIN_CASES}+ cases.")
    return lines, best_open


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "info"
    if cmd == "train":
        train()
    else:
        net = load()
        print("no duel.pt yet" if net is None else
              f"duel.pt trained on {torch.load(DUEL_PATH, map_location='cpu')['n']} moments")
