"""Launcher settings survive bad input and report failed writes instead of silently losing changes."""
import json
import os
import pathlib
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

with tempfile.TemporaryDirectory() as tmp:
    os.environ["AKAYUKI_SETTINGS"] = str(pathlib.Path(tmp) / "prefs.json")
    import akayuki_qt as aq  # noqa: E402

    failures = []

    def check(condition, description):
        print(f"{'PASS' if condition else 'FAIL'} {description}")
        if not condition:
            failures.append(description)

    defaults = aq.load_settings()
    check(defaults["snow"] and defaults["pinned"] == [] and aq.SETTINGS_ERROR is None,
          "missing file uses clean defaults without a warning")

    aq.SETTINGS_FILE.write_text("{broken", encoding="utf-8")
    recovered = aq.load_settings()
    check(recovered["snow"] and "Couldn't read" in aq.SETTINGS_ERROR,
          "invalid JSON falls back to defaults with a warning")

    malformed = '{"snow":"false","pinned":"coach","check_updates":true,"update_checked":1' + "0" * 400 + "}"
    aq.SETTINGS_FILE.write_text(malformed, encoding="utf-8")
    sanitized = aq.load_settings()
    check(sanitized["snow"] is True and sanitized["pinned"] == [] and sanitized["check_updates"] is True
          and sanitized["update_checked"] == 0,
          "malformed preference types cannot poison valid settings")
    check("Some launcher settings were invalid" in aq.SETTINGS_ERROR,
          "malformed preference types produce a warning")

    original = aq.SETTINGS_FILE
    nested = pathlib.Path(tmp) / "new" / "folder" / "prefs.json"
    aq.SETTINGS_FILE = nested
    aq.save_settings({"snow": False})
    check(json.loads(nested.read_text(encoding="utf-8")) == {"snow": False} and
          not nested.with_suffix(".tmp").exists(), "save creates a custom settings directory atomically")

    blocker = pathlib.Path(tmp) / "not-a-directory"
    blocker.write_text("file", encoding="utf-8")
    aq.SETTINGS_FILE = blocker / "prefs.json"
    try:
        aq.save_settings({"snow": True})
    except OSError:
        failed_write_reported = True
    else:
        failed_write_reported = False
    aq.SETTINGS_FILE = original
    check(failed_write_reported, "failed settings writes raise an explicit error")

    if failures:
        raise SystemExit(f"{len(failures)} settings checks failed: {failures}")
