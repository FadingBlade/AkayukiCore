#!/usr/bin/env python3
"""Run every verification script in tests/verify with one Python and list pass / fail / skip.

    .venv-live\\Scripts\\python tests\\verify\\run_all.py                 all tests, this Python (3.13)
    .venv-lab\\Scripts\\python tests\\verify\\run_all.py                  the same on 3.15
    python tests/verify/run_all.py t4                                    only names containing "t4"
    python tests/verify/run_all.py --out reports/suite.json              also save codes, times, last lines

Each script runs on its own (cwd = the project folder, 10 min limit). A script that says it skips (no game
video, a missing optional package) still exits 1 in some older tests: those show as "skip?" when the last
lines say SKIP / not found / No module named, so you can tell them from real failures.
Runs nothing in the game and opens no window. Added in the 11 Dec code audit (reports/code_audit_20261211.md).
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SKIP_RE = re.compile(r"\bSKIP|No module named|not found|no footage|git lfs pull", re.I)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("filter", nargs="?", default="", help="only tests whose file name contains this")
    ap.add_argument("--out", help="save the results as JSON here")
    ap.add_argument("--timeout", type=float, default=600)
    a = ap.parse_args()
    tests = sorted(p for p in HERE.glob("*.py")
                   if (p.name.startswith("t") or p.name.endswith("_check.py")) and a.filter in p.name)
    res, counts = {}, {"pass": 0, "FAIL": 0, "skip?": 0}
    print(f"{len(tests)} tests on Python {sys.version.split()[0]} ({sys.executable})")
    for p in tests:
        t0 = time.time()
        try:
            r = subprocess.run([sys.executable, str(p)], cwd=str(ROOT), capture_output=True, text=True,
                               timeout=a.timeout, encoding="utf-8", errors="replace")
            code, txt = r.returncode, r.stdout + "\n" + r.stderr
        except subprocess.TimeoutExpired as e:
            code, txt = "timeout", str(e.stdout or "")
        tail = [ln for ln in txt.splitlines() if ln.strip()][-6:]
        verdict = "pass" if code == 0 else ("skip?" if SKIP_RE.search("\n".join(tail)) else "FAIL")
        counts[verdict] += 1
        res[p.name] = {"code": code, "verdict": verdict, "s": round(time.time() - t0, 1), "tail": tail}
        print(f"  {verdict:5s} {p.name:40s} {res[p.name]['s']:6.1f} s" +
              ("" if code == 0 else f"   {tail[-1][:90] if tail else ''}"), flush=True)
    print(f"\n{counts['pass']} pass, {counts['FAIL']} fail, {counts['skip?']} skip?  (of {len(tests)})")
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    sys.exit(1 if counts["FAIL"] else 0)


if __name__ == "__main__":
    main()
