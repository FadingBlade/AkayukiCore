#!/usr/bin/env python3
"""
AKAYUKI torch.compile helper (lab only, design 8.6 / 14.5).

torch.compile's GPU backend (Inductor) writes Triton kernels and builds a small C launcher for
each. On Windows Triton's bundled TinyCC can't compile against Python 3.15's headers
(pyport.h: "no supported thread-local variable storage classifier"), so the launcher is built with
MSVC instead: this module finds Visual Studio with vswhere, runs vcvars64.bat once, copies its
environment into this process and sets CC=cl.

    import akayuki_compile as C
    net = C.compile_model(net, mode="default")   # compiled, or the same net (eager) + a one-line note

    python tools/akayuki_compile.py               # self-test: compiles one kernel, checks the result

Everything is guarded: no Triton, no MSVC, no CUDA or a failed compile -> eager mode and a
one-line note. Meant for .venv-lab; .venv-live has no Triton, so there it always falls back. It
changes nothing but this process's environment variables.
"""
import os
import pathlib
import shutil
import subprocess
import sys
import time

_MSVC = None            # None = not tried yet, else True / False


def _vswhere():
    for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles")):
        if base:
            p = pathlib.Path(base) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
            if p.exists():
                return p
    return None


def setup_msvc(post=print):
    """Make MSVC (cl.exe) usable for Triton in this process. Returns True if CC=cl works."""
    global _MSVC
    if _MSVC is not None:
        return _MSVC
    if os.name != "nt":
        _MSVC = True                              # Linux / macOS: Triton uses gcc / clang
        return _MSVC
    if shutil.which("cl"):                        # already in a VS developer prompt
        os.environ.setdefault("CC", "cl")
        _MSVC = True
        return _MSVC
    _MSVC = False
    vw = _vswhere()
    if vw is None:
        post("  (torch.compile: Visual Studio not found (no vswhere.exe); running eager)")
        return _MSVC
    try:
        inst = subprocess.run([str(vw), "-latest", "-products", "*", "-requires",
                               "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                               "-property", "installationPath"],
                              capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
    except Exception as e:
        post(f"  (torch.compile: vswhere failed: {e}; running eager)")
        return _MSVC
    bat = pathlib.Path(inst[0]) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat" if inst else None
    if bat is None or not bat.exists():
        post("  (torch.compile: no MSVC x64 tools in Visual Studio; running eager)")
        return _MSVC
    # A stray quote in PATH (e.g. '...Windows Performance Toolkit"') breaks vcvars64.bat
    # ("\NVIDIA was unexpected at this time"). Strip quotes from the copy we hand to it.
    env = dict(os.environ)
    env["PATH"] = ";".join(p.replace('"', "") for p in env.get("PATH", "").split(";") if p.strip('"'))
    try:
        r = subprocess.run(f'cmd /s /c ""{bat}" >nul 2>&1 && set"', env=env, shell=False,
                           capture_output=True, text=True, timeout=120)
    except Exception as e:
        post(f"  (torch.compile: vcvars64.bat failed: {e}; running eager)")
        return _MSVC
    new = {}
    for line in r.stdout.splitlines():
        k, sep, v = line.partition("=")
        if sep and k:
            new[k] = v
    if r.returncode != 0 or "PATH" not in {k.upper() for k in new}:
        post(f"  (torch.compile: vcvars64.bat exited {r.returncode}; running eager)")
        return _MSVC
    for k, v in new.items():
        os.environ[k] = v
    os.environ["CC"] = "cl"
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")   # Triton 3.9's default; silences its warning
    _MSVC = shutil.which("cl") is not None
    if not _MSVC:
        post("  (torch.compile: cl.exe not on PATH after vcvars64.bat; running eager)")
    return _MSVC


def available(post=print):
    """True if torch.compile can build GPU kernels here (CUDA + Triton + a C compiler)."""
    try:
        import torch
        if not torch.cuda.is_available():
            post("  (torch.compile: no CUDA; running eager)")
            return False
        import triton  # noqa: F401
    except Exception as e:
        post(f"  (torch.compile: Triton not installed ({type(e).__name__}); running eager)")
        return False
    return setup_msvc(post)


def compile_model(model, mode="default", post=print, **kw):
    """torch.compile(model, mode=mode) if it can work here, else model unchanged (+ a note).
    mode None / "off" / "eager" = no compile. Compilation itself happens on the first call:
    use warm_up() so a failure there also falls back to eager."""
    if mode in (None, "", "off", "eager"):
        return model
    if not available(post):
        return model
    import torch
    try:
        return torch.compile(model, mode=mode, **kw)
    except Exception as e:
        post(f"  (torch.compile failed: {type(e).__name__}: {e}; running eager)")
        return model


def warm_up(fn, eager_fn, *args, post=print):
    """Call fn(*args) once (that compiles it). On failure post a note and return eager_fn."""
    try:
        fn(*args)
        return fn
    except Exception as e:
        msg = str(e).strip().splitlines()[0][:160] if str(e).strip() else ""
        post(f"  (torch.compile failed on first call: {type(e).__name__}: {msg}; running eager)")
        return eager_fn


def selftest(post=print):
    """Compile one fused GELU kernel through Triton + MSVC and compare it with eager."""
    import torch
    post(f"Python {sys.version.split()[0]}, torch {torch.__version__}")
    if not available(post):
        return False
    import triton
    post(f"Triton {triton.__version__}, CC={os.environ.get('CC')}, cl={shutil.which('cl')}")
    torch._dynamo.reset()

    def f(x):
        return torch.nn.functional.gelu(x * 1.5 + 0.25)

    x = torch.randn(4096, 1024, device="cuda")
    t0 = time.perf_counter()
    try:
        y = torch.compile(f)(x)
        torch.cuda.synchronize()
    except Exception as e:
        post(f"FAILED: {type(e).__name__}: {str(e).strip()[:400]}")
        return False
    dt = time.perf_counter() - t0
    err = (y - f(x)).abs().max().item()
    post(f"compiled a GELU kernel in {dt:.1f} s, max difference vs eager {err:.1e}")
    return err < 1e-4


if __name__ == "__main__":
    sys.exit(0 if selftest() else 1)
