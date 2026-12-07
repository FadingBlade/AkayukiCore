#!/usr/bin/env python3
"""
Model packs: the models you can pick in the launcher (like picking a model tier).

A model pack is a folder in models/ with a model.json manifest next to its network files:

    models/akayuki_v2/
      model.json         {"id": "akayuki-2", "name": "Akayuki 2", "version": "2.0", ...}
      model.pt           the coach network     (any of the roles below; leave out what didn't change)
      duel.pt            the sword-fight model
      metrics.json       optional: what the pack scored (shown in the picker)

"Your models" (id "local") is always there: the files right in models/, trained on your own
sessions. It is the default, so nothing changes until you pick something else. The choice is kept
in models/active.json (not in git) and every tool reads it through akayuki_paths.py; $AKAYUKI_MODEL
overrides it for one run. A pack with "locked": true (the default) is never overwritten: whatever
you train on top of it goes to its mine/ folder and is used from then on.

    python tools/akayuki_models.py                     list the packs (* = in use) and any problems
    python tools/akayuki_models.py use akayuki-2       switch to a pack (local = your own models)
    python tools/akayuki_models.py new akayuki_v2 --name "Akayuki 2" --version 2.0 \\
           --tagline "Sharper parry reads" [--roles coach,duel] [--requires 1.1] [--badge NEW]
                                                       make a pack from the models in models/ now
                                                       (copies them; refuses an existing folder)

manifest keys: id, name, version (required); tagline, description, badge, released (YYYY-MM-DD),
requires (lowest AKAYUKI version that can run it), order (smaller = higher in the list),
locked (default true), files {role: file name} with roles coach, duel, blade, range, agent.
"""
import argparse
import datetime
import json
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import akayuki_paths as P  # noqa: E402

APP_VERSION = "1.0.0"          # bump when a release changes what the networks look like
ROLE_TEXT = {"coach": "coach", "duel": "sword fight", "blade": "sword finder", "range": "distance",
             "agent": "bot"}
LFS_HEAD = b"version https://git-lfs"


def vtuple(v):
    out = []
    for part in str(v).split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def file_state(p):
    """'' if the file is usable, else what is wrong with it"""
    try:
        if p.stat().st_size < 300 and p.read_bytes().startswith(LFS_HEAD):
            return "not downloaded (git lfs pull)"
    except OSError:
        return "missing"
    return ""


class Pack:
    """one entry in the picker"""

    def __init__(self, pid, name, version="", tagline="", description="", badge="", released="",
                 requires="", order=100, locked=True, files=None, folder=None, metrics=None):
        self.id, self.name, self.version = pid, name, str(version)
        self.tagline, self.description, self.badge = tagline, description, badge
        self.released, self.requires, self.order, self.locked = released, str(requires or ""), order, locked
        self.files = files or {}
        self.folder = folder
        self.metrics = metrics or {}
        self.problems = []        # any of these: can't be picked
        self.warning = ""

    @property
    def local(self):
        return self.id == P.LOCAL_PACK

    @property
    def usable(self):
        return not self.problems

    @property
    def tuned(self):
        """you have trained this shipped pack further (its mine/ folder has files)"""
        return self.folder is not None and any((self.folder / "mine").glob("*.pt"))

    def paths(self):
        """role -> file this pack would use"""
        if self.local:
            return {r: P.MODELS / f for r, f in P.ROLE_FILES.items() if (P.MODELS / f).exists()}
        out = {}
        for r, f in self.files.items():
            mine = self.folder / "mine" / pathlib.Path(f).name
            out[r] = mine if mine.exists() else self.folder / f
        return out

    def size_mb(self):
        return sum(p.stat().st_size for p in self.paths().values() if p.exists()) / 1e6

    def roles_text(self):
        return " · ".join(ROLE_TEXT[r] for r in P.ROLE_FILES if r in self.paths()) or "no networks yet"


def local_pack():
    pk = Pack(P.LOCAL_PACK, "Your models", tagline="Trained on your own sessions",
              description="The networks right in models/. Each coach session and training run "
                          "updates these.", badge="", order=10_000, locked=False, folder=None)
    # always selectable (it is the way back), so what is wrong here is a warning, not a problem
    if not pk.paths():
        pk.warning = "nothing trained yet: play a coach session first"
    else:
        pk.warning = next((f"{p.name} {st}" for p in pk.paths().values() if (st := file_state(p))), "")
    return pk


def load_pack(mf):
    """a Pack from models/<folder>/model.json (problems listed on it), or None if it isn't a manifest"""
    try:
        m = json.loads(mf.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        pk = Pack(mf.parent.name, mf.parent.name, folder=mf.parent)
        pk.problems.append(f"model.json unreadable ({e.__class__.__name__})")
        return pk
    if not isinstance(m, dict):
        return None
    pk = Pack(str(m.get("id") or mf.parent.name), str(m.get("name") or mf.parent.name), m.get("version", ""),
              m.get("tagline", ""), m.get("description", ""), m.get("badge", ""), m.get("released", ""),
              m.get("requires", ""), int(m.get("order", 100)), bool(m.get("locked", True)),
              {str(k): str(v) for k, v in (m.get("files") or {}).items()}, mf.parent)
    mpath = mf.parent / "metrics.json"
    if mpath.exists():
        try:
            pk.metrics = json.loads(mpath.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    for key in ("id", "name", "version"):
        if not m.get(key):
            pk.problems.append(f"model.json has no {key}")
    unknown = sorted(set(pk.files) - set(P.ROLE_FILES))
    if unknown:
        pk.problems.append(f"unknown role(s) {', '.join(unknown)} (use {', '.join(P.ROLE_FILES)})")
    if not pk.files:
        pk.problems.append("model.json lists no files")
    for r, p in pk.paths().items():
        st = file_state(p)
        if st:
            pk.problems.append(f"{p.name} {st}")
            break
    if pk.requires and vtuple(pk.requires) > vtuple(APP_VERSION):
        pk.problems.append(f"needs AKAYUKI {pk.requires} or newer (this is {APP_VERSION}): update the program")
    return pk


def packs():
    """every pack: shipped ones by order then newest first, then Your models"""
    found, seen = [], {P.LOCAL_PACK}
    for mf in sorted(P.MODELS.glob("*/model.json")):
        pk = load_pack(mf)
        if pk is None:
            continue
        if pk.id in seen:
            pk.problems.append(f"id '{pk.id}' is used twice")
        seen.add(pk.id)
        found.append(pk)
    found.sort(key=lambda k: (k.order, tuple(-x for x in vtuple(k.version)), k.name.lower()))
    return found + [local_pack()]


def active_id():
    """the id in use, as the tools see it (falls back to local when the pack is gone)"""
    return P.active_pack()[0]


def set_active(pid):
    """remember the pack the tools use from now on (models/active.json)"""
    P.MODELS.mkdir(exist_ok=True)
    tmp = P.ACTIVE_MODEL_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"id": pid, "since": datetime.datetime.now().isoformat(timespec="seconds")},
                              indent=1), encoding="utf-8")
    tmp.replace(P.ACTIVE_MODEL_FILE)


def new_pack(folder, name, version, tagline="", roles=None, requires="", badge="", description=""):
    """copy the networks in models/ into models/<folder>/ with a model.json: the release step"""
    dest = P.MODELS / folder
    if dest.exists():
        raise SystemExit(f"models/{folder} already exists: pick a new folder (packs are never overwritten)")
    roles = roles or [r for r, f in P.ROLE_FILES.items() if (P.MODELS / f).exists()]
    missing = [r for r in roles if r not in P.ROLE_FILES or not (P.MODELS / P.ROLE_FILES[r]).exists()]
    if missing:
        raise SystemExit(f"no network for: {', '.join(missing)} (have: "
                         f"{', '.join(r for r, f in P.ROLE_FILES.items() if (P.MODELS / f).exists()) or 'none'})")
    pid = folder.lower().replace("_v", "-").replace("_", "-")
    if any(k.id == pid for k in packs()):
        raise SystemExit(f"a pack with id '{pid}' already exists")
    dest.mkdir(parents=True)
    for r in roles:
        shutil.copy2(P.MODELS / P.ROLE_FILES[r], dest / P.ROLE_FILES[r])
    m = {"id": pid, "name": name, "version": str(version), "tagline": tagline, "description": description,
         "badge": badge, "released": datetime.date.today().isoformat(), "requires": requires or APP_VERSION,
         "order": 100, "locked": True, "files": {r: P.ROLE_FILES[r] for r in roles}}
    (dest / "model.json").write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    return dest, m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("list")
    u = sub.add_parser("use")
    u.add_argument("id")
    n = sub.add_parser("new")
    n.add_argument("folder", help="folder name in models/, e.g. akayuki_v2")
    n.add_argument("--name", required=True)
    n.add_argument("--version", required=True)
    n.add_argument("--tagline", default="")
    n.add_argument("--description", default="")
    n.add_argument("--badge", default="")
    n.add_argument("--requires", default="")
    n.add_argument("--roles", default="", help=f"comma list of {','.join(P.ROLE_FILES)} (default: all you have)")
    a = ap.parse_args(argv)
    if a.cmd == "use":
        ids = {k.id: k for k in packs()}
        if a.id not in ids:
            print(f"No pack '{a.id}'. Have: {', '.join(ids)}")
            return 1
        if not ids[a.id].usable:
            print(f"{ids[a.id].name} can't be used: {'; '.join(ids[a.id].problems)}")
            return 1
        set_active(a.id)
        print(f"Using {ids[a.id].name} from now on.")
        return 0
    if a.cmd == "new":
        dest, m = new_pack(a.folder, a.name, a.version, a.tagline,
                           [r for r in a.roles.split(",") if r] or None, a.requires, a.badge, a.description)
        print(f"Made {dest.relative_to(P.ROOT).as_posix()} (id {m['id']}): {', '.join(m['files'])}")
        return 0
    cur = active_id()
    print(f"AKAYUKI {APP_VERSION}: model packs in {P.MODELS}")
    for k in packs():
        mark = "*" if k.id == cur else " "
        ver = f" {k.version}" if k.version else ""
        print(f" {mark} {k.id:18s} {k.name}{ver}  [{k.roles_text()}]" + ("  (trained further: mine/)" if k.tuned else ""))
        for prob in k.problems + ([k.warning] if k.warning else []):
            print(f"     ! {prob}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
