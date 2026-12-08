"""Cosmetics catalogue (assets/cosmetics.json) and what uses it.

    .venv-live\\Scripts\\python tests\\verify\\t31_cosmetics.py
    .venv-lab\\Scripts\\python  tests\\verify\\t31_cosmetics.py

No game, no GPU, no Studio. Checks: the catalogue is complete and your loadout names exist in it;
studio/lua/Cosmetics.lua carries the same 20 body colours, shape counts, skin names and measured blade
colours as the json; the own-blade check (red skins measured, orange unchecked, others not covered) and
the start-up warning; meta.json gets the cosmetics block; BladeNet's augment is unchanged with the hue
switch off (same random draws, same picture) and, with it on, recolours the frame and stops teaching
your blade on it; the changed Luau files have balanced blocks (a crude check: Studio isn't run here).
"""
import json
import pathlib
import random
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import akayuki_cosmetics as K  # noqa: E402

FAILS = []
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAILS.append(what)


cat = K.load()
pal = cat["body_palette"]["rgb"]
check(len(pal) == 20 and len(cat["body_palette"]["names"]) == 20, "20 body colours with names")
check(len(cat["outfits"]) == 10 and len(cat["head_items"]) == 25, "10 outfits, 25 head items")
check(len(cat["blade_skins"]["katana"]) == 7 and len(cat["blade_skins"]["tachi"]) == 3, "7 katana + 3 tachi skins")
fams = {s["family"] for w in ("katana", "tachi") for s in cat["blade_skins"][w]}
check(fams == {"red", "dark_blue", "green", "purple", "orange", "striped", "steel", "branch"}, f"blade colour families {sorted(fams)}")
check(set(K.red_skins()) == {("katana", "Forged"), ("katana", "Akayuki"), ("tachi", "Izanami's Woe")},
      "red skins enemies can carry: Forged katana, Akayuki, Izanami's Woe")

# loadouts: catalogue screenshot copy and recorder_profile.json agree and exist in the catalogue
lo_cat = {k: v for k, v in cat["loadout_from_screenshots"].items() if k != "about"}
prof = json.loads((ROOT / "assets" / "recorder_profile.json").read_text(encoding="utf-8"))
lo_prof = {k: v for k, v in prof["cosmetics"].items() if k != "about"}
check(lo_cat == lo_prof, "recorder_profile.json cosmetics = the screenshot loadout")
check(lo_prof["outfit"] in [o["name"] for o in cat["outfits"]], "loadout outfit exists")
check(lo_prof["head"] in [h["name"] for h in cat["head_items"]], "loadout head item exists")
check(K.skin("katana", lo_prof["katana_skin"]) is not None and K.skin("tachi", lo_prof["tachi_skin"]) is not None,
      "loadout skins exist")
check(all(0 <= v < 20 for v in lo_prof["body_colours"].values()) and len(lo_prof["body_colours"]) == 6,
      "loadout body colours: 6 parts, palette indexes")

# own-blade check
st = {w: s for w, _n, s, _ in K.own_blade_check(lo_prof)}
check(st == {"katana": "measured", "tachi": "measured"}, f"your red skins are covered by the colour rules {st}")
check(K.own_blade_warning(lo_prof) is None, "no start-up warning for your loadout")
other = dict(lo_prof, katana_skin="Shoots and Leaves", tachi_skin="Forged")
st = {w: s for w, _n, s, _ in K.own_blade_check(other)}
check(st == {"katana": "not_covered", "tachi": "not_covered"}, "green katana / silver tachi: not covered")
w = K.own_blade_warning(other)
check(w is not None and "Shoots and Leaves" in w and "Forged" in w, "start-up warning names them")
st = {w: s for w, _n, s, _ in K.own_blade_check(dict(lo_prof, katana_skin="Communiblade"))}
check(st["katana"] == "unchecked", "orange katana: unchecked, not claimed as covered")
st = {w: s for w, _n, s, _ in K.own_blade_check(dict(lo_prof, katana_skin="Nope"))}
check(st["katana"] == "unknown", "unknown skin name reported")

# Cosmetics.lua agrees with the json
lua = (ROOT / "studio" / "lua" / "Cosmetics.lua").read_text(encoding="utf-8")


def block(name):
    m = re.search(r"C\.%s = \{(.*?)\n\}" % name, lua, re.S)
    return m.group(1) if m else ""


lpal = [list(map(int, t)) for t in re.findall(r"rgb\((\d+), (\d+), (\d+)\)", block("PALETTE"))]
check(lpal == pal, "Cosmetics.lua PALETTE = the 20 json colours, same order")


def counts(name):
    m = re.search(r"C\.%s = \{(.*?)\}" % name, lua, re.S)
    return {k: int(v) for k, v in re.findall(r"(\w+) = (\d+)", m.group(1))} if m else {}


def shape_counts(items):
    out = {}
    for it in items:
        out[it["shape"]] = out.get(it["shape"], 0) + 1
    return out


hj = shape_counts(cat["head_items"])
hj["helmet_face"] = hj.get("helmet_face", 0)
check(counts("HEAD_SHAPES") == hj, f"HEAD_SHAPES = one per shop item {hj}")
check(counts("OUTFIT_SHAPES") == shape_counts(cat["outfits"]), "OUTFIT_SHAPES = one per shop item")
for weapon, name in (("katana", "KATANA_SKINS"), ("tachi", "TACHI_SKINS")):
    rows = re.findall(r'name = "([^"]+)", family = "(\w+)",(?: style = "\w+",)? color = rgb\((\d+), (\d+), (\d+)\)',
                      block(name))
    js = cat["blade_skins"][weapon]
    check([r[0] for r in rows] == [s["name"] for s in js] and [r[1] for r in rows] == [s["family"] for s in js],
          f"{name}: same names and families as the json")
    check(all(list(map(int, r[2:])) == s["rgb"] for r, s in zip(rows, js) if s["rgb"] is not None),
          f"{name}: measured colours copied exactly")

# meta.json block
import akayuki_recorder as R  # noqa: E402
m = R.session_meta(profile=prof)
check(m.get("cosmetics") == lo_prof, "meta.json gets your cosmetics (without the 'about' text)")
check(R.session_meta(profile={}).get("cosmetics") is None, "no cosmetics in the profile -> null, no crash")

# BladeNet augment: hue switch off = unchanged; on = recoloured, own blade not taught
try:
    import numpy as np
    from PIL import Image
    import akayuki_bladenet as B
    ok = True
except Exception as e:                                  # torch missing in this venv
    print(f"skip BladeNet checks ({e})")
    ok = False
if ok:
    rs = np.random.RandomState(0)
    img = Image.fromarray(rs.randint(0, 255, (208, 384, 3), np.uint8))
    blades = [[0.3, 0.4, 0.5, 0.6]]
    own = [0.5, 0.9, 0.6, 0.7]

    def run(**kw):
        random.seed(5)
        out = B.augment(img.copy(), [list(b) for b in blades], list(own), None, out_size=(384, 208), **kw)
        return out, random.random()
    (a1, n1), (a2, n2) = run(), run(hue_p=0.0)
    check(np.array_equal(np.asarray(a1[0]), np.asarray(a2[0])) and a1[1:4] == a2[1:4] and n1 == n2,
          "hue_p=0: same picture, labels and random draws as before")
    (a3, _n3) = run(hue_p=1.0)
    check(a3[3] is False, "hue_p=1: your blade is not taught on a recoloured frame")
    check(a3[1] == a1[1], "hue_p=1: enemy blade labels unchanged")
    red = Image.new("RGB", (8, 8), (200, 30, 30))
    g = np.asarray(B.hue_shift(red, 1 / 3)).reshape(-1, 3).mean(0)
    check(g[1] > g[0] + 100 and g[1] > g[2] + 100, f"hue_shift turns red to green {g.round().tolist()}")
    check(B.HUE_P == 0.0, "HUE_P off by default (not measured yet)")


# crude Luau block balance: function / if / do (for, while, plain do) / repeat open; end / until close
def balance(src):
    src = re.sub(r"--\[(=*)\[.*?\]\1\]", "", src, flags=re.S)
    src = re.sub(r"--[^\n]*", "", src)
    src = re.sub(r'"(\\.|[^"\\])*"' + r"|'(\\.|[^'\\])*'", '""', src)
    src = re.sub(r"\[(=*)\[.*?\]\1\]", '""', src, flags=re.S)
    toks = re.findall(r"\b(function|if|do|repeat|end|until|then|elseif)\b", src)
    depth = 0
    for t in toks:
        if t in ("function", "if", "do", "repeat"):
            depth += 1
        elif t in ("end", "until"):
            depth -= 1
            if depth < 0:
                return depth
    return depth


for f in ("Cosmetics.lua", "DuelOutfit.lua", "OutfitBuilder.lua", "SynthDriver.lua", "InstallFromDisk.lua",
          "BladeBuilder.lua", "DuelFighter.lua"):
    d = balance((ROOT / "studio" / "lua" / f).read_text(encoding="utf-8"))
    check(d == 0, f"{f}: blocks balanced (crude check, depth {d})")

print(f"\n{len(FAILS)} FAILED" if FAILS else "\nall passed", f" (Python {sys.version.split()[0]})")
sys.exit(1 if FAILS else 0)
