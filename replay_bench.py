#!/usr/bin/env python3
"""Replay bench launcher: python replay_bench.py <video> [--split] [--limit N]. See bench/replay_bench.py."""
import pathlib
import runpy
import sys

sys.argv[0] = str(pathlib.Path(__file__).resolve().parent / "bench" / "replay_bench.py")
runpy.run_path(sys.argv[0], run_name="__main__")
