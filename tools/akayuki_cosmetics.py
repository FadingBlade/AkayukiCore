#!/usr/bin/env python3
"""
AKAYUKI cosmetics: every look a fighter and their blade can have (assets/cosmetics.json, from the
shop screens, game v1.4.6), and what that means for the vision.

    python tools/akayuki_cosmetics.py            summary + checks of your loadout
    python tools/akayuki_cosmetics.py --json     the same as JSON

What the vision takes from it:
  * Blade skins change a blade's COLOUR only. Blade type (katana / dual / iai / tachi / one hand /
    tanto) comes from shape, length and hands, never from colour.
  * The own-blade colour rules (akayuki_vision.BLADE_RED / BLADE_HOT) were measured on your red
    skin. own_blade_check() says whether the skin you have equipped is covered by them.
  * Several enemy skins are red too (Forged katana, Akayuki, Izanami's Woe), so "red blade" never
    means "your blade" on its own: position, the aim dot or BladeNet's own head decide.
"""
import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402

CATALOGUE = P.ASSETS / "cosmetics.json"
# blade colour families the own-blade colour rules were measured on (red edge + hot core). An
# orange skin passes the same thresholds by its colour (Communiblade, measured icon (188, 89, 51):
# R-G 99, R-B 137) but was never checked in game, so it is reported as "unchecked", not as covered.
RULES_MEASURED = {"red"}
RULES_MAY_PASS = {"orange"}
WEAPON_OF_BLADE = {"katana": "katana", "katana_dual": "katana", "katana_iai": "katana",
                   "tachi": "tachi", "tachi_onehand": "tachi", "tanto": None}

_cache = None


def load(path=None):
    """-> the catalogue dict (assets/cosmetics.json is read once; another path is read every time)"""
    global _cache
    if path is not None:
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if _cache is None:
        _cache = json.loads(CATALOGUE.read_text(encoding="utf-8"))
    return _cache


def skin(weapon, name, cat=None):
    """weapon 'katana' / 'tachi', skin name (case ignored) -> the skin dict, or None"""
    cat = cat or load()
    for s in cat["blade_skins"].get(weapon, []):
        if s["name"].lower() == str(name).lower():
            return s
    return None


def red_skins(cat=None):
    """-> [(weapon, name)] of skins in the red family: enemies can carry a red blade too"""
    cat = cat or load()
    return [(w, s["name"]) for w in ("katana", "tachi") for s in cat["blade_skins"][w] if s["family"] == "red"]


def loadout(profile=None):
    """Your cosmetics: recorder_profile.json 'cosmetics' if set, else the catalogue's
    loadout_from_screenshots. -> dict (outfit, head, katana_skin, tachi_skin, body_colours)"""
    if profile is None:
        try:
            profile = json.loads((P.ASSETS / "recorder_profile.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            profile = {}
    lo = profile.get("cosmetics")
    if not lo:
        lo = {k: v for k, v in load()["loadout_from_screenshots"].items() if k != "about"}
    return lo


def own_blade_check(lo=None, cat=None):
    """-> [(weapon, skin, status, note)] for your katana and tachi skins.
    status: 'measured' (the colour rules were measured on this family), 'unchecked' (should pass
    the thresholds but was never checked in game), 'not_covered' (the colour rules can't see it:
    BladeNet's own-blade head, or new colour rules, are needed), 'unknown' (not in the catalogue)"""
    cat = cat or load()
    lo = lo or loadout()
    out = []
    for weapon in ("katana", "tachi"):
        name = lo.get(f"{weapon}_skin")
        if not name:
            continue
        s = skin(weapon, name, cat)
        if s is None:
            out.append((weapon, name, "unknown", "not in assets/cosmetics.json: add it"))
        elif s["family"] in RULES_MEASURED:
            out.append((weapon, s["name"], "measured", "the own-blade colour rules were measured on this colour"))
        elif s["family"] in RULES_MAY_PASS:
            out.append((weapon, s["name"], "unchecked",
                        f"{s['family']} should pass the red thresholds but was never checked in game"))
        else:
            out.append((weapon, s["name"], "not_covered",
                        f"{s['family']} blade: the own-blade colour rules (red glow) won't find it; "
                        "use BladeNet's own-blade head (label your blade with this skin) or switch back"))
    return out


def own_blade_warning(lo=None):
    """-> one line for the coach/vision start-up, or None when your skins are covered"""
    try:
        bad = [f"{w} {n} ({st})" for w, n, st, _ in own_blade_check(lo) if st in ("not_covered", "unknown")]
    except (OSError, ValueError, KeyError):
        return None
    if not bad:
        return None
    return ("your blade is read by rules and a BladeNet head made on your red skin; not covered: "
            + ", ".join(bad) + " (label frames of it, or switch back)")


def palette(cat=None):
    """-> the 20 body colours [(r, g, b)]"""
    return [tuple(c) for c in (cat or load())["body_palette"]["rgb"]]


def summary(cat=None):
    cat = cat or load()
    fam = {}
    for w in ("katana", "tachi"):
        for s in cat["blade_skins"][w]:
            fam.setdefault(s["family"], []).append(f"{w}:{s['name']}")
    shapes = {}
    for h in cat["head_items"]:
        shapes.setdefault(h["shape"], []).append(h["name"])
    return {"outfits": {sh: [o["name"] for o in cat["outfits"] if o["shape"] == sh]
                        for sh in sorted({o["shape"] for o in cat["outfits"]})},
            "head_shapes": shapes, "blade_families": fam, "body_colours": len(cat["body_palette"]["rgb"]),
            "red_enemy_skins": red_skins(cat), "loadout": loadout(), "own_blade": own_blade_check()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    s = summary()
    if a.json:
        print(json.dumps(s, indent=1))
        return
    print(f"{sum(len(v) for v in s['outfits'].values())} outfits: "
          + "; ".join(f"{k} {len(v)}" for k, v in s["outfits"].items()))
    print(f"{sum(len(v) for v in s['head_shapes'].values())} head items: "
          + "; ".join(f"{k} {len(v)}" for k, v in s["head_shapes"].items()))
    print("blade skins by colour: " + "; ".join(f"{k} {len(v)}" for k, v in s["blade_families"].items()))
    print(f"{s['body_colours']} body colours per body part")
    print("red skins enemies can carry: " + ", ".join(f"{w} {n}" for w, n in s["red_enemy_skins"]))
    lo = s["loadout"]
    print(f"your loadout: {lo.get('outfit')}, {lo.get('head')}, katana {lo.get('katana_skin')}, "
          f"tachi {lo.get('tachi_skin')}")
    for w, n, st, note in s["own_blade"]:
        print(f"  {w} {n}: {st} ({note})")


if __name__ == "__main__":
    main()
