#!/usr/bin/env python3
"""
AKAYUKI Agent - a separate AI that learns to play from the sessions the coach recorded,
then plays by pressing keys itself and records NEW sessions the coach can train on.

    python tools/akayuki_agent.py train                   learn from data/sessions/*.npz -> models/agent.pt
    python tools/akayuki_agent.py play --dry-run          watch what it WOULD press (sends nothing)
    python tools/akayuki_agent.py play                    play for real (F9 pause, F10 stop)
    python tools/akayuki_agent.py play --follow           also steer the mouse to follow the cursor dot

The in-game cursor (cyan dot, red outline) is found on screen by the coach's DotTrack. The
agent sees where the dot is and how fast it is moving, predicts where the dot should be next
and how fast it should move, and with --follow moves the real mouse to get it there, using the
live dot position as feedback.

How it learns (behaviour cloning, weighted by outcome):
    * it is shown two frames and asked "which keys did the human hold next?"
    * moments in the 3 s before an impact count double, the 3 s before a death count 0.3x
    * sessions the agent recorded itself are used only for their good (pre-impact) moments,
      so it doesn't just copy its own mistakes
Everything it plays is saved as data/sessions/session_agent_*.npz in the coach's own format, so
`python tools/akayuki_coach.py --train-only` learns from it too (and agent play is more varied
than human play, which helps the coach's "what does each key do" model).

Safety: it only presses keys while a window titled "Roblox" is in front, F10 releases every
key and stops, F9 pauses, it stops by itself after --minutes, and it releases all keys
on any crash. Automating input in an online game may break Roblox's or the game's rules and
can get an account banned, so use it somewhere low-stakes (e.g. against NPC enemies, not
other players) and on an account you can afford to lose.
"""
import argparse
import datetime
import random
import sys
import threading
import time

import numpy as np

try:
    import mss
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from PIL import Image
    from pynput import keyboard, mouse
except ImportError as e:
    print(f"Missing package ({e}). Run: pip install -r setup/requirements.txt")
    sys.exit(1)

def _load_coach():
    """Find the coach next to this file, even if it was saved as akayuki_coach (1).py etc."""
    import importlib.util
    import pathlib
    here = pathlib.Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    try:
        import akayuki_coach
        return akayuki_coach
    except ModuleNotFoundError:
        pass
    found = sorted(here.glob("akayuki_coach*.py"))
    if not found:
        print(f"Can't find akayuki_coach.py in {here}. Put akayuki_agent.py in the same "
              "folder as the coach.")
        sys.exit(1)
    spec = importlib.util.spec_from_file_location("akayuki_coach", found[0])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["akayuki_coach"] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load_coach()
VIS, DUEL = C.VIS, C.DUEL       # vision + sword model (None if they failed to load)

KEYS, K, TICK, FW, FH = C.KEYS, C.K, C.TICK, C.FW, C.FH
AGENT_PATH = C.P.AGENT_NET
SPEED_SCALE = 2.0           # dot speed 2 screen-widths/s = 1.0 to the network
VIS_N = VIS.VIS_DIM if VIS else 0
NF = 5 + VIS_N + 1          # dot (x, y, vx, vy, seen) + what the vision saw + "vision present"
AGENT_VERSION = 4
# extra keybinds the agent may tap by rule (not learned): X = draw the sword with no poise
# cost when it has been sheathed for a while
DRAW_KEY = "x"
NOUT = K + 5                # keys, look dx dy, next dot x y, next dot speed
MOUSE_SCALE = 10.0          # turning 10% of the screen width in one tick = 1.0 to the network
DEFAULT_MASK = ["e", "q"]   # e would sheathe the sword, q toggles lock-on: you do those yourself
# Never pressed, whatever --mask says (CLAUDE.md hard rule): R = weapon wipe (an unstoppable animation that
# stuns you), Z = unequip, M = menu. R is one of the learned keys, so the network can ask for it; Hands
# refuses it at the last step, where the key would really be sent.
NEVER_PRESS = frozenset({"r", "z", "m"})
BLOCKED_VEC = np.array([k in NEVER_PRESS for k in KEYS])
# The only inputs the bot may send (design section 9 / CLAUDE.md): Hands refuses every other key at the
# last step, so a new learned key or a tap() of something else can't reach the game (audit 11 Dec, B3).
ALLOWED_KEYS = frozenset({"w", "a", "s", "d", "shift", "f", "e", "x", "space", "q", "mouse_left",
                          "mouse_right"})

# a few simple moves tried at random when --explore is on, to give the coach varied data
MACROS = [["w", "shift"], ["a", "shift"], ["d", "shift"], ["s", "shift"], ["f"],
          ["mouse_left"], ["w", "mouse_left"], ["a"], ["d"]]


def vec(names):
    v = np.zeros(K, bool)
    for n in names:
        v[KEYS.index(n)] = True
    return v


# ----------------------------------------------------------------------- model
class Policy(nn.Module):
    """Two stacked frames + the cursor dot's state (x, y, vx, vy, seen) -> logits for each
    key, how far to turn the mouse (dx, dy), where the dot should be next (x, y) and how fast
    it should be moving."""

    def __init__(self):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.ReLU())

        self.enc = nn.Sequential(blk(6, 32), blk(32, 64), blk(64, 96), blk(96, 128),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(128 + NF, 128), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(128, NOUT))

    def forward(self, x, d):
        return self.head(torch.cat([self.enc(x), d], 1))   # raw outputs


def dot_feat(row, vis_row=None):
    """One recorded cursor row [x, y, dx, dy, path, seen, peak, mean] (+ optional vision row)
    -> the NF numbers the network is shown. Missing parts get neutral values / zeros."""
    row = np.asarray(row, np.float32)
    if row.shape[-1] < C.DOT_COLS or row[5] <= 0.5:
        d = np.array([0.5, 0.5, 0, 0, 0], np.float32)
    else:
        d = np.array([row[0], row[1], np.clip(row[2] * MOUSE_SCALE, -1, 1),
                      np.clip(row[3] * MOUSE_SCALE, -1, 1), 1.0], np.float32)
    v = np.zeros(VIS_N + 1, np.float32)
    if VIS_N and vis_row is not None and len(vis_row) == VIS_N:
        v[:VIS_N] = DUEL.vis_feat(np.asarray(vis_row)[None])[0] if DUEL else vis_row
        v[VIS_N] = 1.0
    return np.concatenate([d, v])


def decode(out):
    """raw outputs -> (key probabilities, look dx dy, next dot (x, y) 0..1, speed in widths/s)"""
    sig = 1 / (1 + np.exp(-out))
    return sig[:K], out[K:K + 2], sig[K + 2:K + 4], float(sig[K + 4]) * SPEED_SCALE


# ------------------------------------------------------------------------ data
def load_data(val_frac=0.15):
    """-> (train, val, n_human, n_agent, n_old); train/val = (prev, cur, keys, weight, aux, has,
    feat). Input is frames (i-1, i) plus the dot's state at i; the label is what the human did
    after seeing frame i: the keys held at tick i+1, and where the dot went by tick i+1
    (aux = look dx, look dy, next x, next y, speed). Sessions recorded before dot tracking
    (n_old) still teach the keys but have no dot labels."""
    parts = {"tr": [[] for _ in range(7)], "va": [[] for _ in range(7)]}
    n_h = n_a = n_old = 0
    for p in sorted(C.DATA_DIR.glob("session_*.npz")) if C.DATA_DIR.exists() else []:
        try:
            d = np.load(p)
            f, a, y = d["frames"], d["actions"], d["y"]
            m = d["mouse"] if "mouse" in d.files else None
            vs = VIS.upgrade_rows(d["vision"]) if (VIS and "vision" in d.files) else None
        except Exception:
            continue
        if len(f) < 20 or a.shape[1] != K:
            continue
        if vs is not None and (len(vs) != len(f) or vs.shape[1] != VIS_N):
            vs = None
        prev, cur, lab, yy = f[:-2], f[1:-1], a[2:], y[2:]
        if m is not None and m.ndim == 2 and m.shape[0] == len(f) and m.shape[1] >= C.DOT_COLS:
            nxt = m[2:]
            feat = np.stack([dot_feat(r, None if vs is None else vs[i + 1])
                             for i, r in enumerate(m[1:-1])])
            has = (nxt[:, 5] > 0.5).astype(np.float32)
            aux = np.concatenate([np.clip(nxt[:, 2:4] * MOUSE_SCALE, -1, 1), nxt[:, 0:2],
                                  np.clip(nxt[:, 7:8] / SPEED_SCALE, 0, 1)], 1).astype(np.float32)
        else:                                  # recorded before cursor-dot tracking existed
            feat = np.tile(dot_feat(np.zeros(C.DOT_COLS)), (len(cur), 1))
            aux = np.zeros((len(cur), 5), np.float32)
            has = np.zeros(len(cur), np.float32)
            n_old += len(cur)
        if "agent" in p.name:              # learn only from the agent's own good moments
            w = np.where(yy > 0, 2.0, 0.0).astype(np.float32)
            cut = len(cur)
            n_a += len(cur)
        else:
            w = np.where(yy > 0, 2.0, np.where(yy < 0, 0.3, 1.0)).astype(np.float32)
            cut = int(len(cur) * (1 - val_frac))   # hold out the end of each human session
            n_h += len(cur)
        for name, sl in (("tr", slice(0, cut)), ("va", slice(min(cut + 4, len(cur)), None))):
            for j, arr in enumerate((prev, cur, lab, w, aux, has, feat)):
                parts[name][j].append(arr[sl])

    def cat(lst):
        return tuple(np.concatenate(x) if x else None for x in lst)

    return cat(parts["tr"]), cat(parts["va"]), n_h, n_a, n_old


def _batch(prev, cur, feat, idx, dev, augment=False):
    x = C.make_input(torch.from_numpy(prev[idx]), torch.from_numpy(cur[idx])).to(dev)
    if augment:
        x = (x * torch.empty(len(idx), 1, 1, 1, device=dev).uniform_(0.85, 1.15)).clamp(0, 1)
    return x, torch.from_numpy(feat[idx]).to(dev)


@torch.no_grad()
def predict_all(net, prev, cur, feat, dev):
    """-> key probabilities, look (dx, dy), next dot (x, y), speed (0..1 of SPEED_SCALE)"""
    net.eval()
    keys, look, pos, spd = [], [], [], []
    for s in range(0, len(cur), 256):
        idx = np.arange(s, min(s + 256, len(cur)))
        with torch.autocast("cuda", dtype=torch.float16, enabled=str(dev).startswith("cuda")):
            o = net(*_batch(prev, cur, feat, idx, dev)).float()
        keys.append(torch.sigmoid(o[:, :K]).cpu().numpy())
        look.append(o[:, K:K + 2].cpu().numpy())
        pos.append(torch.sigmoid(o[:, K + 2:K + 4]).cpu().numpy())
        spd.append(torch.sigmoid(o[:, K + 4]).cpu().numpy())
    return (np.concatenate(keys), np.concatenate(look), np.concatenate(pos),
            np.concatenate(spd))


def report(p, lab, mask, pl=None, tl=None, has=None, pp=None, ps=None, aux=None, feat=None):
    """Held-out check: for each key, how often it was really held vs how often the model
    says to hold it, and precision/recall. 'always off' scores 0 recall."""
    print(f"\nHeld-out check on {len(lab)} unseen moments (threshold 0.5):")
    print(f"  {'key':12s} {'really held':>11s} {'model says':>11s} {'precision':>10s} {'recall':>8s}")
    for i, k in enumerate(KEYS):
        t, pr = lab[:, i] > 0.5, p[:, i] > 0.5
        tp = int((t & pr).sum())
        prec = tp / pr.sum() if pr.sum() else float("nan")
        rec = tp / t.sum() if t.sum() else float("nan")
        note = "  (masked)" if k in mask else ""
        print(f"  {k:12s} {t.mean():11.3f} {pr.mean():11.3f} {prec:10.2f} {rec:8.2f}{note}")
    cov = [i for i in range(K) if (lab[:, i] > 0.5).sum() >= 20]
    exact = float(((p[:, cov] > 0.5) == (lab[:, cov] > 0.5)).all(1).mean()) if cov else 0.0
    base = float(((lab[:, cov] > 0.5) == (lab[:, cov] > 0.5).mean(0).round()).all(1).mean()) if cov else 0.0
    print(f"  whole key-combination right: {exact * 100:.0f}% "
          f"(guessing the commonest combination per key: {base * 100:.0f}%)")
    if pl is not None and has is not None and (has > 0).sum() >= 50:
        m = has > 0
        r2 = 1 - float(((pl[m] - tl[m]) ** 2).sum()) / max(float((tl[m] ** 2).sum()), 1e-9)
        print(f"\nCursor turning on {int(m.sum())} unseen moments: the model explains "
              f"{max(r2, 0) * 100:.0f}% of your cursor movement "
              "(0% = no better than assuming it never moves).")
        if pp is not None:
            err = float(np.abs(pp[m] - aux[m, 2:4]).mean()) * 100
            seen_in = feat[:, 4] > 0.5
            mm = m & seen_in
            base = float(np.abs(feat[mm, 0:2] - aux[mm, 2:4]).mean()) * 100 if mm.any() else float("nan")
            print(f"Where the dot goes next: off by {err:.1f}% of the screen on average "
                  f"(just assuming it stays put: {base:.1f}%).")
            print(f"Dot speed: average error {float(np.abs(ps[m] - aux[m, 4]).mean()) * SPEED_SCALE:.2f} "
                  f"screen-widths/s (actual average {float(aux[m, 4].mean()) * SPEED_SCALE:.2f}).")


def agent_loss(out, lab, w, ax, hm, pw):
    """per-moment loss -> mean; the same terms for training and the held-out check"""
    l_keys = F.binary_cross_entropy_with_logits(out[:, :K], lab, pos_weight=pw,
                                                reduction="none").mean(1)
    l_look = F.smooth_l1_loss(out[:, K:K + 2], ax[:, 0:2], reduction="none").mean(1)
    l_pos = F.smooth_l1_loss(torch.sigmoid(out[:, K + 2:K + 4]), ax[:, 2:4], reduction="none").mean(1)
    l_spd = F.smooth_l1_loss(torch.sigmoid(out[:, K + 4]), ax[:, 4], reduction="none")
    l_dot = (3.0 * l_look + 10.0 * l_pos + 10.0 * l_spd) * hm
    return ((l_keys + l_dot) * w).mean()


PATIENCE = 6            # stop after this many epochs without a better held-out loss (0 = never)


def train(args, log=None):
    """log: a list that gets one dict per epoch (seconds, train and held-out loss) for the epoch
    sweep (tools/akayuki_epochs.py). The epoch with the best held-out loss is the one saved."""
    (ptr, ctr, ltr, wtr, atr, htr, ftr), (pva, cva, lva, wva, ava, hva, fva), n_h, n_a, n_old = \
        load_data()
    if ptr is None or len(ctr) < 300:
        print("Not enough recorded data yet. Play a few coach sessions first "
              "(need roughly 300+ moments).")
        return
    import akayuki_paths as P
    dev = P.torch_device()
    n = len(ctr)
    rate = (ltr * wtr[:, None]).sum(0) / max(wtr.sum(), 1e-6)
    pw = torch.tensor(np.clip(np.sqrt((1 - rate) / np.maximum(rate, 1e-4)), 1, 4),
                      dtype=torch.float32, device=dev)
    print(f"Training on {n} moments ({n_h} human, {n_a} agent) on {dev}; "
          f"{0 if pva is None else len(cva)} held out.")
    n_dot = int(htr.sum())
    if n_dot == 0:
        print("No cursor-dot data in these sessions yet (they were recorded before dot "
              "tracking), so it can't learn to follow the cursor. Record new coach sessions.")
    else:
        print(f"Cursor dot tracked for {n_dot} of {n} moments"
              + (f" ({n_old} older moments teach the keys only)." if n_old else "."))
    net = Policy().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    lab_t, w_t = torch.from_numpy(ltr).to(dev), torch.from_numpy(wtr).to(dev)
    ax_t, hm_t = torch.from_numpy(atr).to(dev), torch.from_numpy(htr).to(dev)
    fp16 = dev == "cuda"                                   # FP16 maths + loss scaling on the GPU
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    has_val = pva is not None and len(cva) >= 50
    if has_val:
        v_t = tuple(torch.from_numpy(z).to(dev) for z in (lva, wva, ava, hva))

    @torch.no_grad()
    def val_loss():
        net.eval()
        tot_v = 0.0
        for s in range(0, len(cva), 256):
            idx = np.arange(s, min(s + 256, len(cva)))
            ti = torch.from_numpy(idx).to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                out = net(*_batch(pva, cva, fva, idx, dev))
            tot_v += float(agent_loss(out.float(), *(z[ti] for z in v_t), pw)) * len(idx)
        return tot_v / len(cva)

    patience = getattr(args, "patience", PATIENCE)
    best, since = None, 0
    for ep in range(args.epochs):
        t_ep = time.perf_counter()
        net.train()
        perm = np.random.permutation(n)
        tot, cnt = 0.0, 0
        for b in range(0, n, 128):
            idx = perm[b:b + 128]
            if len(idx) < 4:
                continue
            x, d = _batch(ptr, ctr, ftr, idx, dev, augment=True)
            ti = torch.from_numpy(idx).to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
                out = net(x, d)
            loss = agent_loss(out.float(), lab_t[ti], w_t[ti], ax_t[ti], hm_t[ti], pw)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
            cnt += 1
        v = val_loss() if has_val else None
        if log is not None:
            log.append({"epoch": ep + 1, "seconds": time.perf_counter() - t_ep,
                        "train": tot / max(cnt, 1), "val": v})
        if v is not None and (best is None or v < best[0]):
            best = (v, ep, {k: t.detach().clone() for k, t in net.state_dict().items()})
            since = 0
        elif v is not None:
            since += 1
        if (ep + 1) % 3 == 0 or ep == args.epochs - 1:
            print(f"  epoch {ep + 1}/{args.epochs}  loss {tot / max(cnt, 1):.4f}"
                  + ("" if v is None else f"  held-out {v:.4f}"))
        if patience and since >= patience:
            print(f"  stopping at epoch {ep + 1}: no better held-out loss for {patience} epochs")
            break
    if best is not None:
        net.load_state_dict(best[2])
        print(f"  kept epoch {best[1] + 1} (best held-out loss {best[0]:.4f})")
    global AGENT_PATH
    AGENT_PATH = C.P.save_path(AGENT_PATH)            # a shipped model pack stays as shipped
    C.P.save_model({"state": net.state_dict(), "keys": KEYS, "version": AGENT_VERSION, "nf": NF,
                    "has_mouse": n_dot > 0, "has_vision": bool((ftr[:, -1] > 0).any())},
                   AGENT_PATH)
    print(f"Saved {AGENT_PATH}")
    if pva is not None and len(cva) >= 50:
        pk, pl, pp, ps = predict_all(net, pva, cva, fva, dev)
        report(pk, lva, set(args.mask), pl, ava[:, 0:2], hva, pp, ps, ava, fva)
        print("\nIf 'recall' is near 0 for the keys you care about (attack, dash, kick), the "
              "model has not learned them yet: record more varied play before trusting it.")


# ----------------------------------------------------------------------- hands
def is_game_title(title):
    """The game window's title is exactly "Roblox" (the same rule akayuki_vision.roblox_rect uses).
    A substring test also matched Roblox Studio, a roblox.com browser tab or a file named roblox*."""
    return title == "Roblox"


def roblox_in_front():
    if sys.platform != "win32":
        return True
    try:
        import ctypes
        u = ctypes.windll.user32
        h = u.GetForegroundWindow()
        n = u.GetWindowTextLengthW(h)
        buf = ctypes.create_unicode_buffer(n + 1)
        u.GetWindowTextW(h, buf, n + 1)
        return is_game_title(buf.value)
    except Exception:
        return False                     # can't tell which window is in front: send nothing


class Hands:
    """Presses and releases keys. In dry-run mode it only remembers what it would hold."""

    def __init__(self, dry, swipe_px=0):
        self.dry, self.swipe = dry, swipe_px
        self.kb = None if dry else keyboard.Controller()
        self.ms = None if dry else mouse.Controller()
        self.down = np.zeros(K, bool)
        self.refused = 0                          # presses of a NEVER_PRESS key that were blocked
        self.halted = False                       # F10 was pressed: release everything, press nothing more
        self.lock = threading.RLock()             # the F10 listener thread and the play loop both use the keys
        self._f10 = None
        if not dry:
            # F10 = stop + release all (CLAUDE.md), straight from the listener thread, so it works even when
            # the play loop is stuck in a grab or a GPU call (audit 11 Dec, B2). The play loop's own F10
            # handler still ends the loop. pynput listeners are daemon threads.
            self._f10 = keyboard.Listener(on_press=self._on_key)
            self._f10.start()

    def _on_key(self, key):
        if key == keyboard.Key.f10:
            self.halt()

    def halt(self):
        """Release every key and button now and refuse all later presses (F10)."""
        with self.lock:
            self.halted = True
            self.release_all()

    def _do(self, key, press):
        name = str(key).lower()
        if press and (name in NEVER_PRESS or name not in ALLOWED_KEYS or self.halted):
            if name in NEVER_PRESS or name not in ALLOWED_KEYS:
                self.refused += 1                # never sent, not even in a dry run's bookkeeping
            return
        if self.dry:
            return
        if key == "mouse_left" or key == "mouse_right":
            b = mouse.Button.left if key == "mouse_left" else mouse.Button.right
            (self.ms.press if press else self.ms.release)(b)
            if press and key == "mouse_left" and self.swipe:
                for _ in range(3):
                    self._move(self.swipe // 3, 0)
                    time.sleep(0.02)
            return
        k = {"space": keyboard.Key.space, "shift": keyboard.Key.shift}.get(key, key)
        (self.kb.press if press else self.kb.release)(k)

    def look(self, dx, dy, steps=4):
        """Turn the camera by (dx, dy) pixels as a few small relative mouse moves."""
        if self.dry or self.halted or (not dx and not dy):
            return
        for i in range(steps):
            sx = int(round(dx * (i + 1) / steps)) - int(round(dx * i / steps))
            sy = int(round(dy * (i + 1) / steps)) - int(round(dy * i / steps))
            if self.halted:
                return
            self._move(sx, sy)
            time.sleep(0.03)

    def _move(self, sx, sy):
        """One relative mouse move. pynput's move() is SetCursorPos on Windows (an absolute jump the game
        ignores once it locks the cursor), so Windows gets a relative mouse_event, as look() always did."""
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.mouse_event(0x0001, sx, sy, 0, 0)   # MOUSEEVENTF_MOVE: relative
        else:
            self.ms.move(sx, sy)

    def set(self, want):
        with self.lock:
            want = np.array(want, bool) & ~BLOCKED_VEC
            if self.halted:
                want[:] = False
            for i, k in enumerate(KEYS):
                if bool(want[i]) != bool(self.down[i]):
                    self._do(k, bool(want[i]))
            self.down = np.array(want, bool)

    def tap(self, key, hold=0.05):
        """Press and release one extra keybind (e.g. 'x' = draw) that isn't a learned key. The release is in
        a finally, so Ctrl+C or an error during the hold can't leave the key down."""
        name = str(key).lower()
        if name in NEVER_PRESS or name not in ALLOWED_KEYS:
            self.refused += 1
            return
        if self.dry or self.halted:
            return
        with self.lock:
            self._do(key, True)
        try:
            time.sleep(hold)
        finally:
            self._do(key, False)

    def release_all(self):
        with self.lock:
            # release everything, even if we think it's up; X too (tap()'s calm draw, not a learned key)
            for k in list(KEYS) + [DRAW_KEY]:
                try:
                    self._do(k, False)
                except Exception:
                    pass
            self.down[:] = False


def mark_event(marks, i, mk):
    i = max(0, min(i, len(marks) - 1))
    for j in (i, i - 1, i + 1, i - 2, i + 2):
        if 0 <= j < len(marks) and marks[j] == 0:
            marks[j] = mk
            return True
    return False


def save_session(frames, acts, marks, mouse=None, vision=None):
    y = np.zeros(len(frames), np.float32)
    for i, m in enumerate(marks):
        if m != 0:
            for j in range(max(0, i - C.HTICKS), i + 1):
                if y[j] == 0:
                    y[j] = m
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = C.DATA_DIR / f"session_agent_{datetime.datetime.now():%Y%m%d_%H%M%S}.npz"
    extra = {"mouse": np.stack(mouse)} if mouse else {}
    if vision is not None:
        extra["vision"] = np.stack(vision)
        ev = np.zeros((len(frames), 3), np.float32)        # impact, parry, hit (coarse)
        ev[:, 0] = np.asarray(marks) > 0
        ev[:, 2] = np.asarray(marks) < 0
        extra["events"] = ev
    np.savez_compressed(path, frames=np.stack(frames), actions=np.stack(acts), y=y, **extra)
    try:      # CLAUDE.md: every recorded session is tagged (game version, control mode, settings)
        import akayuki_recorder as REC
        REC.tag_legacy_session(path.stem, source="sparring bot (akayuki_agent.py)")
    except Exception as e:  # noqa: BLE001  (the session itself is saved; say what's missing)
        print(f"[session not tagged in legacy_meta.json: {e}]")
    return path


def decide(p, pe, down, mask, args):
    """Smooth the probabilities, then hold a key once it passes on_th and release it
    below off_th, so keys aren't flickering every tick."""
    pe = args.smooth * pe + (1 - args.smooth) * p
    want = np.where(down, pe > args.off_th, pe > args.on_th) & mask
    if args.explore and random.random() < args.explore:
        want = vec(random.choice(MACROS)) & mask      # --mask holds while exploring too (audit B1)
    return want, pe


# ------------------------------------------------------------------------ play
def follow_step(target, cur, speed, W, H, args):
    """Mouse movement (pixels) for this tick that drags the dot from `cur` toward `target`
    (both 0..1 on the screen). The size of the step is the remaining distance times
    --follow-gain (the dot's real position is read every tick, so mistakes correct
    themselves), and no bigger than what the predicted speed allows in one tick."""
    ex, ey = (target[0] - cur[0]) * W, (target[1] - cur[1]) * H
    sx, sy = ex * args.follow_gain, ey * args.follow_gain
    if args.invert_y:
        sy = -sy
    dist = float(np.hypot(sx, sy))
    cap = float(np.clip(speed * W * TICK * 1.5, 15, args.max_look))
    if dist > cap:
        sx, sy = sx * cap / dist, sy * cap / dist
    if np.hypot(ex, ey) < args.dead_zone * W:      # close enough: don't jitter
        return (0, 0)
    return int(round(sx)), int(round(sy))


def play(args):
    if not AGENT_PATH.exists():
        print("No agent.pt yet. Run:  python tools/akayuki_agent.py train")
        return
    import akayuki_paths as P
    dev = P.torch_device()
    ck = torch.load(AGENT_PATH, map_location="cpu")
    if ck.get("version") != AGENT_VERSION or ck.get("nf") != NF:
        print("agent.pt is from an older version (before vision support). Retrain it:  "
              "python tools/akayuki_agent.py train")
        return
    if (args.look or args.follow) and not ck.get("has_mouse"):
        print("Note: this agent was trained without cursor-dot data, so --look / --follow "
              "will do nothing useful. Record new coach sessions, then retrain.")
    if args.follow and args.look:
        print("Note: --follow replaces --look (it steers by where the dot should be).")
    net = Policy()
    net.load_state_dict(ck["state"])
    net.to(dev).eval()
    mask = np.array([k not in set(args.mask) and k not in NEVER_PRESS for k in KEYS])
    hands = Hands(args.dry_run, args.swipe_px)
    stop, paused = threading.Event(), [False]

    def on_press(key):
        if key == keyboard.Key.f10:
            stop.set()
        elif key == keyboard.Key.f9:
            paused[0] = not paused[0]
            print("PAUSED" if paused[0] else "RESUMED", flush=True)

    lis = keyboard.Listener(on_press=on_press)
    lis.start()
    src = VIS.ScreenSource(args.monitor) if VIS else None  # one shared grab of the game area
    vis = VIS.VisionTrack(args.monitor, source=src) if VIS else None   # blades, threats, deaths
    dot = watch = None             # cursor dot / flash watchers: started with the screen grab
    det = C.EventDetector(impacts=False, deaths=vis is None)
    frames, acts, marks, mouse_rec, vis_rec = [], [], [], [], []
    no_blade_since = None
    counts = {"good": 0, "bad": 0}
    print(("DRY RUN: nothing will be pressed. " if args.dry_run else "LIVE: ") +
          f"switch to Roblox now. F9 pause, F10 stop. Starting in {args.delay}s...", flush=True)
    try:
        if stop.wait(args.delay):
            return
        if src:
            src.start()
        # each in its own process when it shares the screen grab (see akayuki_watch.py)
        watch = C.start_flash_watcher(args.monitor, C.FLASH_HZ, src, print)
        dot = C.start_dot_watcher(args.monitor, C.DOT_HZ, src, print)
        if vis:
            vis.start()
        start, start_pc = time.time(), time.perf_counter()
        end = start + args.minutes * 60
        pe, last_want, dead_until, nxt, tick_n = np.zeros(K), np.zeros(K, bool), 0.0, start, 0
        me, look_px = np.zeros(2), (0, 0)
        pp, ps, d_feat = np.array([0.5, 0.5]), 0.0, dot_feat(np.zeros(C.DOT_COLS))
        tgt_txt = ""
        with mss.MSS() as sct:
            mon = sct.monitors[args.monitor if 0 < args.monitor < len(sct.monitors) else 1]
            while not stop.is_set() and time.time() < end:
                arr = src.latest()[2] if src else None
                if arr is None:
                    shot = sct.grab(mon)
                    arr = np.frombuffer(shot.bgra, np.uint8).reshape(shot.height, shot.width, 4)
                elif src.rect:
                    mon = src.rect                 # steer in game-area pixels
                stats = C.stats_from_rgb(arr[::8, ::8, :3])
                img = Image.fromarray(np.ascontiguousarray(arr[..., 2::-1]))
                frames.append(np.asarray(img.resize((FW, FH), Image.BILINEAR), dtype=np.uint8))
                acts.append(last_want.astype(np.float32))   # keys held when this frame was seen
                row = dot.snapshot()
                mouse_rec.append(row)
                vrow = vis.snapshot() if vis else None
                d_feat = dot_feat(row, vrow)
                if dot.error:
                    print(f"[cursor tracking stopped: {dot.error}]", flush=True)
                    dot.error = None
                marks.append(0)
                now = time.time() - start
                if vrow is not None:
                    vis_rec.append(vrow)
                    for ev_t, kind in vis.take_events():     # deaths, hits, parries, kill feed
                        mk = -1 if kind in ("hit", "death") else 1
                        if kind == "death":
                            dead_until = time.time() + 4      # sit out the death screen
                        if mark_event(marks, int(round((ev_t - start_pc) / TICK)), mk):
                            counts["bad" if mk < 0 else "good"] += 1
                            print(f"[{C.fmt(now)}] {'GOOD' if mk > 0 else 'BAD'} ({kind})", flush=True)
                    # sword put away for 2 s while playing: tap X (draw, no poise cost)
                    if vrow[VIS.VI["own_seen"]] > 0.2:
                        no_blade_since = None
                    elif no_blade_since is None:
                        no_blade_since = time.time()
                    elif (args.auto_draw and not args.dry_run and time.time() - no_blade_since > 2
                          and time.time() > dead_until and not paused[0] and roblox_in_front()):
                        hands.tap(DRAW_KEY)
                        no_blade_since = time.time()
                        print(f"[{C.fmt(now)}] blade not seen for 2 s: pressed X to draw", flush=True)
                for i, mk, why in det.update(stats):
                    if mark_event(marks, i, mk):
                        counts["bad" if mk < 0 else "good"] += 1
                        print(f"[{C.fmt(now)}] {'GOOD' if mk > 0 else 'BAD'} ({why})", flush=True)
                        if mk < 0:
                            dead_until = time.time() + 4      # sit out the death screen
                for ev_t, why in watch.take():
                    if mark_event(marks, int(round((ev_t - start_pc) / TICK)), 1):
                        counts["good"] += 1
                        print(f"[{C.fmt(now)}] GOOD ({why})", flush=True)

                active = (len(frames) >= 2 and not paused[0] and time.time() > dead_until
                          and (args.dry_run or roblox_in_front()))
                if active:
                    x = C.make_input(torch.from_numpy(frames[-2][None]),
                                     torch.from_numpy(frames[-1][None])).to(dev)
                    d = torch.from_numpy(d_feat[None]).to(dev)
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                                         enabled=str(dev).startswith("cuda")):
                        out = net(x, d)[0].float().cpu().numpy()
                    p, look, pos, spd = decode(out)
                    want, pe = decide(p, pe, hands.down, mask, args)
                    me = args.smooth * me + (1 - args.smooth) * look
                    pp = args.smooth * pp + (1 - args.smooth) * pos
                    ps = args.smooth * ps + (1 - args.smooth) * spd
                    W, H = mon["width"], mon["height"]
                    look_px = tuple(int(np.clip(me[i] / MOUSE_SCALE * (W, H)[i]
                                                * args.look_gain, -args.max_look, args.max_look))
                                    for i in (0, 1))
                    if args.follow:
                        cx, cy, ok, _ = dot.current()
                        look_px, tgt_txt = (0, 0), "  dot not visible"
                        if ok:
                            look_px = follow_step(pp, (cx, cy), ps, W, H, args)
                            tgt_txt = (f"  dot ({cx:.2f}, {cy:.2f}) -> ({pp[0]:.2f}, {pp[1]:.2f}) "
                                       f"at {ps:.2f} w/s")
                else:
                    want = np.zeros(K, bool)
                    look_px = (0, 0)
                hands.set(want)
                if (args.look or args.follow) and active:
                    hands.look(*look_px)
                last_want = want
                tick_n += 1
                if tick_n % 4 == 0:
                    held = " + ".join(C.pretty(KEYS[i]) for i in range(K) if want[i]) or "nothing"
                    state = "paused/idle" if not active else "playing"
                    turn = (f"  move ({look_px[0]:+d}, {look_px[1]:+d}) px{tgt_txt if args.follow else ''}"
                            if active else "")
                    print(f"[{C.fmt(now)}] {state}: {held}{turn}", flush=True)
                nxt += TICK
                d = nxt - time.time()
                if d > 0:
                    stop.wait(d)
                else:
                    nxt = time.time()
    finally:
        hands.release_all()
        for w in (watch, dot):
            if w is not None:
                w.stop()
        if vis:
            vis.stop()
        if src:
            src.stop()
        lis.stop()
        if args.dry_run:
            print("\nDry run: nothing saved (no keys were really pressed, so the data would "
                  "mislead the coach).")
        elif len(frames) >= 40:
            path = save_session(frames, acts, marks, mouse_rec,
                                vis_rec if len(vis_rec) == len(frames) else None)
            print(f"\nSaved {len(frames)} moments to {path}")
            print(f"{counts['good']} impacts, {counts['bad']} deaths. Retrain the coach with:  "
                  "python tools/akayuki_coach.py --train-only")
        else:
            print("Too short to save.")


def main():
    ap = argparse.ArgumentParser(description="AKAYUKI agent: learns from your sessions and plays")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="learn from saved sessions")
    t.add_argument("--epochs", type=int, default=12, help="most epochs (epoch sweep 5 Dec: best held-out at 12)")
    t.add_argument("--patience", type=int, default=PATIENCE,
                   help="stop after this many epochs without a better held-out loss (0 = never)")
    t.add_argument("--mask", nargs="*", default=DEFAULT_MASK, help="keys it must never press (R, Z and M are always blocked, whatever this says)")
    p = sub.add_parser("play", help="play and record new sessions")
    p.add_argument("--dry-run", action="store_true", help="show what it would press, send nothing")
    p.add_argument("--minutes", type=float, default=10, help="stop after this long")
    p.add_argument("--monitor", type=int, default=1)
    p.add_argument("--delay", type=int, default=5, help="seconds to switch to Roblox first")
    p.add_argument("--mask", nargs="*", default=DEFAULT_MASK, help="keys it must never press (R, Z and M are always blocked, whatever this says)")
    p.add_argument("--on-th", type=float, default=0.5, help="press a key above this probability")
    p.add_argument("--off-th", type=float, default=0.35, help="release it below this")
    p.add_argument("--smooth", type=float, default=0.5, help="0 = react to every frame, 0.9 = very steady")
    p.add_argument("--explore", type=float, default=0.10,
                   help="chance per tick of trying a random move, for more varied data")
    p.add_argument("--look", action="store_true",
                   help="let it turn the camera with the mouse (off by default; try --dry-run first)")
    p.add_argument("--look-gain", type=float, default=1.0, help="scale camera turning up or down")
    p.add_argument("--follow", action="store_true",
                   help="steer the mouse so the cursor dot follows where the agent thinks it "
                        "should be, at the speed it thinks it should move (try --dry-run first)")
    p.add_argument("--follow-gain", type=float, default=0.5,
                   help="how much of the remaining distance to the target to move per tick "
                        "(0.5 = half). Lower if the dot overshoots, higher if it lags")
    p.add_argument("--invert-y", action="store_true",
                   help="flip the vertical direction of --follow if your mouse is inverted")
    p.add_argument("--dead-zone", type=float, default=0.01,
                   help="--follow stops moving when the dot is this close to its target "
                        "(fraction of screen width)")
    p.add_argument("--max-look", type=int, default=300, help="most pixels it may turn in one tick")
    p.add_argument("--auto-draw", action="store_true",
                   help="tap X (draw, no poise cost) when the blade hasn't been seen for 2 s")
    p.add_argument("--swipe-px", type=int, default=0,
                   help="optional mouse swipe when attacking (untested; 0 = plain click)")
    args = ap.parse_args()
    import akayuki_paths as P
    P.dpi_aware()  # screen/overlay coordinates = real pixels at any display scale
    (train if args.cmd == "train" else play)(args)


if __name__ == "__main__":
    main()
