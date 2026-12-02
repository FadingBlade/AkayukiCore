#!/usr/bin/env python3
"""Serve studio/lua/ on http://127.0.0.1:34999 (this PC only) so Roblox Studio can copy the scripts in
with InstallFromDisk.lua (paste it into Studio's Command Bar). Read-only; Ctrl+C stops it.
Runs on Python 3.13 and 3.15 (standard library only).

    python studio/serve_lua.py
"""
import argparse
import functools
import http.server
import pathlib

LUA = pathlib.Path(__file__).resolve().parent / "lua"
PORT = 34999


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(LUA))
    with http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler) as srv:
        print(f"serving {LUA} on http://127.0.0.1:{PORT} - paste studio/lua/InstallFromDisk.lua into "
              "Studio's Command Bar now; Ctrl+C when done")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
