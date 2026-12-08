"""Test 33: play styles and swords (anticip/blades.py, labeller 3, train.py --cond). No game, no GPU.

1. tags: meta.json own_blade, blades.json ranges, the tag CLI
2. the pose guess is OFF without measured thresholds (everything untagged = unknown); `measure` on tagged
   synthetic sessions finds thresholds that separate the swords, and with them the guess names the right
   family on every stretch (synthetic lengths: a mechanism check, not the game's real lengths)
3. the labeller writes own_blade / opp_blade, puts both on every swing and death, and splits the summary
4. the clip cache carries the cond vector; labels from before labeller 3 read as "unknown"
5. Anticipator(cond_dim=0) is the old model (same weights, same outputs); a cond model starts as the
   old one plus heads that see the sword (FiLM starts at the identity)
6. (torch only) a tiny CPU training run with --cond --cond-heads writes per-sword scores, the "sword unknown" scores
   and cond_dim into model.pt
7. (torch only) --init from an old (no-cond) model into a --cond --cond-heads net works (grown heads start fresh)

    python tests/verify/t33_blades.py
"""
import json
import pathlib
import shutil
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from anticip import blades as BL  # noqa: E402
from anticip import labeller as L  # noqa: E402
from anticip import synth  # noqa: E402

tmp = pathlib.Path(tempfile.mkdtemp(prefix="akayuki_t33_"))
ok = 0
try:
    # 1. tags
    s0 = tmp / "tagged"
    s0.mkdir()
    (s0 / "meta.json").write_text(json.dumps({"own_blade": "iai"}))
    t = np.arange(0, 120000, 1000)
    assert (BL.own_blade(t, BL.load_tags(s0)) == BL.B["iai"]).all()
    BL.tag(s0, own="tachi", from_s=60)
    BL.tag(s0, opp="tanto", from_s=0, to_s=30)
    tags = BL.load_tags(s0)
    own = BL.own_blade(t, tags)
    assert (own[t < 60000] == BL.B["iai"]).all() and (own[t >= 60000] == BL.B["tachi"]).all()
    opp, info = BL.opp_blade(t, None, tags)
    assert np.allclose(opp[t < 30000, BL.B["tanto"]], 1) and np.allclose(opp[t >= 30000, 0], 1)
    assert np.allclose(opp.sum(1), 1)
    try:
        BL.blade_index("nodachi")
        raise AssertionError("an unknown sword name was accepted")
    except ValueError:
        pass
    ok += 1

    # 2. pose guess, synthetic --blades sessions (4 opponents: katana, tachi, tanto, iai)
    synth.main(["--out", str(tmp / "s"), "--sessions", "2", "--swings", "40", "--blades"])
    held = tmp / "s" / "heldout_synth"
    from anticip import interfaces as I
    st = I.load_states(held)
    pose = I.load_pose(held, len(st["t_ms"]))
    hud = I.load_hud(held, st)
    truth = json.loads((held / "blades_truth.json").read_text())
    off = BL.guess_cfg(tmp / "no_such_file.json")                 # nothing measured yet
    probs, guesses = BL.opp_blade(st["t_ms"], pose, {}, hud, off)
    assert np.allclose(probs[:, 0], 1) and not any("family" in g for g in guesses), guesses
    sessions = sorted(q for q in (tmp / "s").iterdir() if (q / "blades.json").exists())
    res = BL.measure(sessions, min_stretches=2)
    for k in ("tanto_max_ratio", "tachi_min_ratio", "sheathed_iai"):
        assert res[k] is not None, (k, res)
    assert BL.measure(sessions[:1], min_stretches=2)["tanto_max_ratio"] is None   # too few tags: stays off
    gf = tmp / "blade_guess.json"
    gf.write_text(json.dumps(res))
    cfg = BL.guess_cfg(gf)
    _, guesses = BL.opp_blade(st["t_ms"], pose, {}, hud, cfg)     # no tags: the pose guess alone
    fam_of = {b: f for f, members in BL.FAMILY.items() for b in members}
    checked = 0
    for g in guesses:
        if "family" not in g:
            continue
        mid = (g["t0_ms"] + g["t1_ms"]) / 2
        true = next(w for a, b, w in truth["opp_ranges"] if a <= mid < b)
        assert g["family"] == fam_of[true], (g, true)
        if true == "iai":
            assert g["guess"] == "iai", g                          # sheathed between cuts
        checked += 1
    assert checked >= 4, guesses
    ok += 1

    # 3. labeller
    lab = L.label_folder(held)
    assert lab["labeller"] >= 3 and lab["own_blade"].shape == (len(st["t_ms"]),)
    assert lab["opp_blade"].shape == (len(st["t_ms"]), BL.NB)
    sw = json.loads((held / "swings.json").read_text())
    assert all("own_blade" in r and "opp_blade" in r for r in sw["swings"])
    assert all("opp_blade" in d for d in sw["deaths"])
    by = sw["summary"]["by_opp_blade"]
    assert set(by) == {"katana", "tachi", "tanto", "iai"}, by
    assert sum(r["swings"] for r in by.values()) == sw["summary"]["swings"]
    assert sw["summary"]["by_own_blade"].keys() == {truth["own"]}
    # every labelled swing's sword is the generator's sword for that swing
    gen = json.loads((held / "truth.json").read_text())
    for r in sw["swings"]:
        g = min(gen, key=lambda x: abs(x["pull0"] - r["start"]))
        assert r["opp_blade"] == g["opp_blade"], (r, g)
    ok += 1

    # 4. cond vector in the clip cache, and old labels
    from anticip import dataset as D
    D.CACHE = tmp / "cache"
    d = D.build_session(held, post=lambda *_: None)
    assert d["cond"].shape == (len(d["clip"]), BL.COND_DIM)
    assert np.allclose(d["cond"][:, :BL.NB].sum(1), 1) and np.allclose(d["cond"][:, BL.NB:].sum(1), 1)
    old = {k: v for k, v in np.load(held / "labels.npz").items() if k not in ("own_blade", "opp_blade")}
    c = D.session_cond(old, np.arange(5))
    assert (c[:, 0] == 1).all() and (c[:, BL.NB] == 1).all()
    ok += 1

    try:
        import torch
    except ImportError:
        torch = None
    if torch is None:
        print(f"t33 blades: PASS {ok}/4 (parts 5-6 SKIPPED: no torch)")
        sys.exit(0)

    # 5. the old model is unchanged; a cond model adds only new parameters
    from anticip.model import Anticipator
    torch.manual_seed(0)
    a = Anticipator("cnn")
    torch.manual_seed(0)
    b = Anticipator("cnn", cond_dim=BL.COND_DIM)
    old_keys = set(a.state_dict())
    new_keys = set(b.state_dict())
    assert old_keys < new_keys and all(k.startswith(("cond_proj", "film")) for k in new_keys - old_keys)
    grown = {k.split(".")[0] for k in old_keys if a.state_dict()[k].shape != b.state_dict()[k].shape}
    assert grown <= {"zone_head", "path_head", "tti_head", "miss_head", "emb_head"}, grown
    a2 = Anticipator("cnn")
    a2.load_state_dict(a.state_dict(), strict=True)
    a.eval()
    a2.eval()
    x = torch.randint(0, 255, (1, 6, 3, 96, 96), dtype=torch.uint8)
    aux = torch.randn(1, 6, a.aux_mean.numel())
    with torch.inference_mode():
        assert torch.equal(a(x, aux)["zone"], a2(x, aux)["zone"])
        b.eval()
        cnd = torch.zeros(1, 6, BL.COND_DIM)
        cnd[..., BL.B["tachi"]] = 1
        cnd[..., BL.NB + BL.B["tanto"]] = 1
        o1, o2 = b(x, aux, cond=cnd), b(x, aux)                   # None = unknown, must run
        assert o1["zone"].shape == o2["zone"].shape == (1, 6, 6)
        hd = Anticipator("cnn", cond_dim=BL.COND_DIM, cond_heads=True).eval()   # one head per sword
        o3 = hd(x, aux, cond=cnd)
        assert o3["zone"].shape == (1, 6, 6) and o3["path"].shape == (1, 6, 18) and o3["tti"].shape == (1, 6)
        z_all = hd.zone_head(torch.zeros(1, hd.zone_head.in_features)).view(BL.NB, 6)
        assert z_all.shape == (BL.NB, 6)
    ok += 1

    # 6. tiny CPU training run with --cond
    from anticip import train as T
    T.CACHE = D.CACHE
    out = tmp / "m"
    T.main(["--synth", "--synth-dir", str(tmp / "s"), "--device", "cpu", "--steps", "3", "--batch", "4",
            "--T", "8", "--cond", "--cond-heads", "--balance-blades", "--out", str(out)])
    m = json.loads((out / "metrics.json").read_text())
    h = m["heldout"]
    assert h["cond"] is True and set(h["by_opp_blade"]) == {"katana", "tachi", "tanto", "iai"}
    assert "sword_unknown" in h and "by_own_blade" in h
    ck = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
    assert ck["cond_dim"] == BL.COND_DIM and ck["blades"] == list(BL.BLADES)
    assert ck["cond_heads"] is True
    net = Anticipator(ck["encoder"], cond_dim=ck["cond_dim"], cond_heads=ck["cond_heads"])
    net.load_state_dict(ck["state_dict"], strict=True)
    ok += 1

    # 7. --init from an old (no-cond) model into a --cond --cond-heads net
    T.main(["--synth", "--synth-dir", str(tmp / "s"), "--device", "cpu", "--steps", "2", "--batch", "4",
            "--T", "8", "--out", str(tmp / "plain")])
    T.main(["--synth", "--synth-dir", str(tmp / "s"), "--device", "cpu", "--steps", "2", "--batch", "4",
            "--T", "8", "--cond", "--cond-heads", "--init", str(tmp / "plain" / "model.pt"),
            "--out", str(tmp / "grown")])
    assert (tmp / "grown" / "model.pt").exists()
    ok += 1
    print(f"t33 blades: PASS {ok}/7")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
