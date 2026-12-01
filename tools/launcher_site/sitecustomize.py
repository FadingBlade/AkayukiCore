"""Graceful stop for tools started from the launcher (akayuki.py). Not used otherwise.

The launcher puts this folder on PYTHONPATH and sets AKAYUKI_STOP_FILE. Python imports
sitecustomize at start-up, so this starts a small thread that waits for that file; when the
launcher's Stop button creates it, the tool gets a KeyboardInterrupt, exactly like Ctrl+C in a
terminal (the coach then trains and writes its report). It works without a console window,
which Ctrl+C / CTRL_BREAK events need. The variable is removed so the tool's own child processes
(the watchers) don't start a thread of their own.
"""
import os

_stop = os.environ.pop("AKAYUKI_STOP_FILE", None)
if _stop:
    import _thread
    import threading
    import time

    def _wait(path=_stop):
        while not os.path.exists(path):
            time.sleep(0.25)
        _thread.interrupt_main()

    threading.Thread(target=_wait, name="akayuki-launcher-stop", daemon=True).start()
