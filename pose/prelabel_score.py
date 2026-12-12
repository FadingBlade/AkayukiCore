#!/usr/bin/env python3
"""Score pre-labels against your corrections (kept / moved / deleted / added per point type).

Your labels ("corr") are the jsons in data/pose/frames you really worked on (--truth reviewed,
the default): marked checked, or edited since prelabel.py wrote them (their shapes no longer
match the hash in prelabel.json). Pre-labels ("pre") come from a scratch folder of re-run
pre-labels (--pred, e.g. from prelabel.py --out) or from git HEAD.

Careful with --truth git (every json that differs from HEAD): on 12 Dec 2026 405 of those 420
files were not your corrections but an untouched prelabel.py re-run of 11 Dec (their hash still
matched prelabel.json), so HEAD-vs-working-tree mostly compared two machine pre-labels.
Nothing is written to data/.

Per point label, per frame: greedy nearest matching (each pre point, in file order, takes the
nearest corr point still free; optional cap --match px):
    kept    = matched and < --near px apart (default 15)
    moved   = matched and >= --near px apart
    deleted = pre point with no match
    added   = corr point with no match

    python pose/prelabel.py --out <scratch dir>           # re-run the pre-labels (v2), then
    python pose/prelabel_score.py --pred <scratch dir>    # score them on the frames you labelled
    python pose/prelabel_score.py --truth git             # the 11 Dec check: HEAD vs working tree
Runs on Python 3.13 and 3.15, stdlib only.
"""
import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
FRAMES = ROOT / "data" / "pose" / "frames"
LABELS = ("head", "chest", "hips", "left_hand", "right_hand", "hilt", "tip")
NEAR = 15.0
MATCH = float("inf")   # no distance cap: any leftover pair is 'moved'


def corrected_files(frames=FRAMES):
    """Names of the frame jsons that differ from HEAD (your corrections)."""
    rel = frames.relative_to(ROOT).as_posix()
    out = subprocess.run(["git", "-C", str(ROOT), "diff", "--name-only", "HEAD", "--", rel],
                         capture_output=True, text=True, check=True).stdout
    return sorted(pathlib.PurePosixPath(x).name for x in out.split() if x.endswith(".json"))


def reviewed_files(frames=FRAMES):
    """Names of the frame jsons you really worked on: checked, or shapes changed since
    prelabel.py wrote them (no prelabel.json entry = not written by prelabel.py = yours)."""
    import hashlib
    sp = frames.parent / "prelabel.json"
    state = json.loads(sp.read_text(encoding="utf-8"))["frames"] if sp.exists() else {}
    out = []
    for jp in sorted(frames.glob("*.json")):
        doc = json.loads(jp.read_text(encoding="utf-8"))
        e = state.get(jp.stem + ".jpg")
        same = e is not None and hashlib.sha1(json.dumps(doc.get("shapes", []), sort_keys=True).encode()).hexdigest() == e.get("hash")
        if doc.get("checked") is True or (doc.get("flags") or {}).get("checked") or not same:
            out.append(jp.name)
    return out


def head_docs(names, frames=FRAMES):
    """{name: committed json doc}, read in one git cat-file --batch call."""
    rel = frames.relative_to(ROOT).as_posix()
    req = "".join(f"HEAD:{rel}/{n}\n" for n in names).encode()
    raw = subprocess.run(["git", "-C", str(ROOT), "cat-file", "--batch"], input=req,
                         capture_output=True, check=True).stdout
    docs, i = {}, 0
    for n in names:
        j = raw.index(b"\n", i)
        hdr = raw[i:j].split()
        if hdr[-1] == b"missing":
            i = j + 1
            continue
        size = int(hdr[2])
        docs[n] = json.loads(raw[j + 1:j + 1 + size].decode("utf-8"))
        i = j + 1 + size + 1
    return docs


def points(doc):
    out = {k: [] for k in LABELS}
    for s in doc.get("shapes", []):
        if s.get("shape_type") == "point" and s.get("label") in out:
            out[s["label"]].append(tuple(s["points"][0][:2]))
    return out


def match(pre, corr, near=NEAR, cap=MATCH):
    """-> (kept, moved, deleted, added) for one label in one frame. Greedy nearest: each pre
    point in file order takes the nearest corr point not yet taken (the 11 Dec baseline rule)."""
    used = set()
    kept = moved = 0
    for a in pre:
        best = None
        for j, b in enumerate(corr):
            if j in used:
                continue
            d = ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5
            if best is None or d < best[0]:
                best = (d, j)
        if best is not None and best[0] < cap:
            used.add(best[1])
            if best[0] < near:
                kept += 1
            else:
                moved += 1
    return kept, moved, len(pre) - kept - moved, len(corr) - len(used)


def score(pre_docs, corr_docs, near=NEAR, cap=MATCH):
    """{label: {pre, kept, moved, deleted, added}} over frames present in both."""
    t = {k: dict(pre=0, kept=0, moved=0, deleted=0, added=0) for k in LABELS}
    for n, cd in corr_docs.items():
        if n not in pre_docs:
            continue
        pp, cp = points(pre_docs[n]), points(cd)
        for k in LABELS:
            kp, mv, de, ad = match(pp[k], cp[k], near, cap)
            r = t[k]
            r["pre"] += len(pp[k])
            r["kept"] += kp
            r["moved"] += mv
            r["deleted"] += de
            r["added"] += ad
    return t


def table(t, title=""):
    lines = [title] if title else []
    lines.append(f"{'point':<11}{'pre':>6}{'kept':>6}{'moved':>7}{'deleted':>9}{'added':>7}")
    for k in LABELS:
        r = t[k]
        lines.append(f"{k:<11}{r['pre']:>6}{r['kept']:>6}{r['moved']:>7}{r['deleted']:>9}{r['added']:>7}")
    return "\n".join(lines)


def load_corrections(frames=FRAMES, truth="git"):
    names = corrected_files(frames) if truth == "git" else reviewed_files(frames)
    return {n: json.loads((frames / n).read_text(encoding="utf-8")) for n in names}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", help="folder of re-run pre-label jsons (default: git HEAD versions)")
    ap.add_argument("--truth", choices=("reviewed", "git"), default="reviewed",
                    help="reviewed (default): frames you checked or edited; git: every json that differs from HEAD")
    ap.add_argument("--near", type=float, default=NEAR)
    ap.add_argument("--match", type=float, default=MATCH, help="max distance for a pre/corr pair")
    ap.add_argument("--json", help="also write the table as json here")
    a = ap.parse_args()
    corr = load_corrections(truth=a.truth)
    if not corr:
        sys.exit("no frames you have labelled in data/pose/frames")
    if a.pred:
        pd = pathlib.Path(a.pred)
        pre = {n: json.loads((pd / n).read_text(encoding="utf-8")) for n in corr if (pd / n).exists()}
    else:
        pre = head_docs(list(corr))
    t = score(pre, corr, a.near, a.match)
    print(table(t, f"{len(pre)} frames scored ({len(corr)} in the truth set, --truth {a.truth})"))
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(t, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
