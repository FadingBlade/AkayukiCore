#!/usr/bin/env python3
"""
AKAYUKI ONNX - the trained networks as FP16 ONNX files, for laptop mode.

On the desktop (PyTorch + CUDA), export() turns the CURRENT trained models into ONNX files in
models/laptop/ (FP16, which DirectML runs natively):
    bladenet.onnx               BladeNet: frame -> enemy / own blade maps
    coach_embed.onnx, coach_q.onnx      the coach network (what you see -> how good each move is)
    duel_state.onnx, duel_q.onnx, duel_enemy.onnx, duel_style.onnx    the sword model
    meta.json                   thresholds, scores, which keys may be advised, versions

On the laptop, ONNX Runtime runs them with DirectML (the Radeon iGPU), falling back to the CPU.
The classes at the bottom stand in for the PyTorch models, so the coach and vision code use
them unchanged. Nothing is trained on the laptop: the models are frozen at export time.

    python tools/akayuki_laptop.py export     (desktop) export + verify + make the laptop bundle
"""
import json
import os
import pathlib
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
import sys  # noqa: E402
sys.path.insert(0, str(HERE))
import akayuki_paths as P  # noqa: E402

MODELS = P.LAPTOP_MODELS
DTYPE = np.float16              # what the ONNX files take and give


# ------------------------------------------------------------------------ export
class _Seq(nn.Module):
    """wrap a sub-network (or a function of the model) as its own exportable module"""

    def __init__(self, fn, *mods):
        super().__init__()
        self.mods = nn.ModuleList(mods)
        self.fn = fn

    def forward(self, *x):
        return self.fn(*x)


def _export(module, inputs, path, names_in, names_out, dynamic):
    module = module.eval()
    torch.onnx.export(module, tuple(inputs), str(path), input_names=names_in, output_names=names_out,
                      dynamic_axes=dynamic, opset_version=17, dynamo=False)


def export(post=print):
    """Export every trained model the desktop has to FP16 ONNX in models/laptop/."""
    import akayuki_bladenet as B
    import akayuki_coach as C
    import akayuki_duel as D
    import akayuki_vision as V
    MODELS.mkdir(parents=True, exist_ok=True)
    dev = P.torch_device()
    meta = {"exported": time.strftime("%Y-%m-%d %H:%M"), "fp16": True, "files": {}}

    # BladeNet: sigmoid included, one frame at a time (laptop mode reads no close-ups)
    ck = torch.load(B.NET_PATH, map_location="cpu")
    B.set_format(*ck.get("in_size", (384, 208)), ck.get("n_in", 3))
    bn = B.BladeNet(ck.get("n_out", 3), B.N_IN)
    bn.load_state_dict(ck["state"])
    bn = bn.to(dev).half().eval()
    m = _Seq(lambda x: torch.sigmoid(bn(x)), bn)
    _export(m, [torch.zeros(1, B.N_IN, B.IN_H, B.IN_W, device=dev, dtype=torch.float16)],
            MODELS / "bladenet.onnx", ["image"], ["maps"], None)
    meta["bladenet"] = {k: ck.get(k) for k in ("thr", "f1", "own", "n_train", "n_pseudo", "f1_crops", "n_out")}
    meta["bladenet"].update(in_w=B.IN_W, in_h=B.IN_H, n_in=B.N_IN, min_f1=B.MIN_F1, min_own=B.MIN_OWN,
                            source_mtime=time.ctime(B.NET_PATH.stat().st_mtime))
    post(f"  bladenet.onnx  (held-out F1 {ck.get('f1', 0):.2f}, your blade {ck.get('own', 0) * 100:.0f}%)")

    # coach network: embed and outcome head, any batch size
    net = C.Net()
    net.load_state_dict(torch.load(C.MODEL_PATH, map_location="cpu"))
    net = net.to(dev).half().eval()
    _export(_Seq(lambda x: net.embed(x), net), [torch.zeros(2, 6, C.FH, C.FW, device=dev, dtype=torch.float16)],
            MODELS / "coach_embed.onnx", ["x"], ["e"], {"x": {0: "n"}, "e": {0: "n"}})
    _export(_Seq(lambda ea: net.q(ea), net), [torch.zeros(2, 128 + C.K, device=dev, dtype=torch.float16)],
            MODELS / "coach_q.onnx", ["ea"], ["q"], {"ea": {0: "n"}, "q": {0: "n"}})
    meta["coach"] = {"K": C.K, "FW": C.FW, "FH": C.FH, "keys": C.KEYS,
                     "key_usage": [float(v) for v in C.key_usage()],
                     "source_mtime": time.ctime(C.MODEL_PATH.stat().st_mtime)}
    post("  coach_embed.onnx + coach_q.onnx")

    # sword model (if trained for this vision version)
    dn = D.load()
    if dn is not None:
        dn = dn.to(dev).half().eval()
        hdim = 128
        _export(_Seq(lambda s: dn.state(s), dn), [torch.zeros(1, D.SEQ, D.IN_DIM, device=dev, dtype=torch.float16)],
                MODELS / "duel_state.onnx", ["seq"], ["h"], None)
        _export(_Seq(lambda ha: dn.q(ha), dn), [torch.zeros(4, hdim + D.ACT_DIM, device=dev, dtype=torch.float16)],
                MODELS / "duel_q.onnx", ["ha"], ["logits"], {"ha": {0: "n"}, "logits": {0: "n"}})
        _export(_Seq(lambda h: dn.enemy(h), dn), [torch.zeros(1, hdim, device=dev, dtype=torch.float16)],
                MODELS / "duel_enemy.onnx", ["h"], ["enemy"], None)
        _export(_Seq(lambda h: dn.style(h), dn), [torch.zeros(1, hdim, device=dev, dtype=torch.float16)],
                MODELS / "duel_style.onnx", ["h"], ["style"], None)
        dck = torch.load(D.DUEL_PATH, map_location="cpu")
        ok, note = D.ready()
        meta["duel"] = {"ready": ok, "note": note, "n_tracked": dck.get("n_tracked", 0),
                        "tip_learned": D.TIP_LEARNED, "parry_learned": D.PARRY_LEARNED,
                        "vis_dim": V.VIS_DIM,
                        "source_mtime": time.ctime(D.DUEL_PATH.stat().st_mtime)}
        post(f"  duel_*.onnx  ({note})")
    else:
        meta["duel"] = None
        post("  (no sword model for this vision version: laptop runs without sword advice)")
    meta["vis_dim"] = V.VIS_DIM
    for p in MODELS.glob("*.onnx"):
        meta["files"][p.name] = round(p.stat().st_size / 1e6, 2)
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
    return meta


# ----------------------------------------------------------------------- runtime
_REFERENCE = os.environ.get("AKAYUKI_ONNX_REFERENCE") == "1"   # testing only: pure-Python runner
_RUN_LOCK = threading.Lock()                                     # see Runner.__call__


def usable_cpus():
    """logical CPUs this process may run on (respects affinity limits; os.cpu_count() doesn't)"""
    try:
        import ctypes
        import ctypes.wintypes as wt
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wt.HANDLE
        k32.GetProcessAffinityMask.argtypes = [wt.HANDLE, ctypes.POINTER(ctypes.c_size_t),
                                               ctypes.POINTER(ctypes.c_size_t)]
        pm, sm = ctypes.c_size_t(), ctypes.c_size_t()
        if k32.GetProcessAffinityMask(k32.GetCurrentProcess(), ctypes.byref(pm), ctypes.byref(sm)):
            return max(1, bin(pm.value).count("1"))
    except Exception:
        pass
    return os.cpu_count() or 4


def laptop_threads():
    """CPU threads for laptop mode: at most 4, and always 2 left for Roblox and the capture"""
    return max(1, min(4, usable_cpus() - 2))


def providers_available():
    try:
        import onnxruntime as ort
        return ort.get_available_providers()
    except Exception:
        return []


class Runner:
    """One ONNX graph. ONNX Runtime with DirectML (GPU) if it's there, else its CPU provider.
    (AKAYUKI_ONNX_REFERENCE=1 uses onnx's slow pure-Python reference runner: for testing the
    files on a machine without ONNX Runtime.)"""

    def __init__(self, path):
        self.path = pathlib.Path(path)
        if _REFERENCE:
            from onnx.reference import ReferenceEvaluator
            self.ref = ReferenceEvaluator(str(self.path))
            self.provider = "onnx-reference (testing)"
            self.inp = [i.name for i in self.ref.proto_.graph.input]
            return
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        provs = [p for p in ("DmlExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        if "DmlExecutionProvider" in provs:
            so.enable_mem_pattern = False                     # required by DirectML
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        else:
            so.intra_op_num_threads = laptop_threads()                   # leave cores for the game
            so.inter_op_num_threads = 1
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")   # idle threads sleep
        self.sess = ort.InferenceSession(str(self.path), so, providers=provs)
        self.provider = self.sess.get_providers()[0]
        self.inp = [i.name for i in self.sess.get_inputs()]

    def __call__(self, *arrays):
        feeds = {n: np.ascontiguousarray(a, DTYPE) for n, a in zip(self.inp, arrays)}
        if _REFERENCE:
            return self.ref.run(None, feeds)
        # DirectML crashes (access violation) when two threads run networks at the same time
        # (found 25/11: live advice on the main thread + BladeNet on the vision thread). One
        # network at a time; each run takes milliseconds.
        with _RUN_LOCK:
            return self.sess.run(None, feeds)


def load_meta():
    p = MODELS / "meta.json"
    if not p.exists():
        raise FileNotFoundError("models/laptop/meta.json missing: on the desktop run  "
                                "python tools/akayuki_laptop.py export  and copy the bundle over")
    return json.loads(p.read_text(encoding="utf-8"))


def _t(a):
    return torch.from_numpy(np.asarray(a, np.float32))


class OnnxBladeDetector:
    """Stands in for akayuki_bladenet.BladeDetector (same attributes and find_tensor)."""

    def __init__(self, meta=None):
        import akayuki_bladenet as B
        self.B = B
        meta = meta or load_meta()
        m = meta["bladenet"]
        self.run = Runner(MODELS / "bladenet.onnx")
        self.thr = m.get("thr") or 0.5
        self.f1 = m.get("f1") or 0.0
        self.own_score = m.get("own") or 0.0
        self.usable = self.f1 >= m.get("min_f1", 0.45)
        self.own_usable = self.own_score >= m.get("min_own", 0.75)
        self.crops = False                       # laptop mode: no close-ups (4x the work)
        self.in_w, self.in_h = m["in_w"], m["in_h"]
        self.n_in = m.get("n_in", 3)
        self.in_size = (self.in_w, self.in_h)
        B.set_format(self.in_w, self.in_h, self.n_in)    # blade ends are scaled by these sizes
        self.info = (f"BladeNet ONNX FP16 on {self.run.provider} (held-out F1 {self.f1:.2f}, "
                     f"your blade {self.own_score * 100:.0f}%; {self.in_w}x{self.in_h}"
                     f"{' + motion' if self.n_in == 4 else ''}; exported {meta['exported']})")
        self.last_own = None
        self.net = None                          # no PyTorch network on the laptop

    @torch.no_grad()
    def find_tensor(self, img_t, crops=None, motion=None):
        x = F.interpolate(img_t[None] / 255.0, size=(self.in_h, self.in_w), mode="bilinear",
                          align_corners=False, antialias=img_t.shape[-1] > self.in_w)
        if self.n_in == 4:
            mm = torch.zeros(1, 1, self.in_h, self.in_w) if motion is None else \
                F.interpolate(motion[None].float(), size=(self.in_h, self.in_w), mode="bilinear",
                              align_corners=False, antialias=motion.shape[-1] > self.in_w)
            x = torch.cat([x, mm.to(x.dtype)], 1)
        prob = _t(self.run(x.cpu().numpy())[0])
        en, self.last_own = self.B.blades_from_prob(prob, self.thr)[0]
        return en


class OnnxCoachNet:
    """Stands in for akayuki_coach.Net in analyse(): embed(x) and q(ea)."""
    device = "cpu"

    def __init__(self):
        self.e = Runner(MODELS / "coach_embed.onnx")
        self.qh = Runner(MODELS / "coach_q.onnx")

    def eval(self):
        return self

    def embed(self, x):
        return _t(self.e(x.cpu().numpy())[0])

    def q(self, ea):
        return _t(self.qh(ea.cpu().numpy())[0])


class OnnxDuelNet:
    """Stands in for akayuki_duel.DuelNet in advise(): state / q / enemy / style."""
    device = "cpu"

    def __init__(self):
        self.s = Runner(MODELS / "duel_state.onnx")
        self.qh = Runner(MODELS / "duel_q.onnx")
        self.en = Runner(MODELS / "duel_enemy.onnx")
        self.st = Runner(MODELS / "duel_style.onnx")

    def eval(self):
        return self

    def state(self, seq):
        return _t(self.s(seq.cpu().numpy())[0])

    def q(self, ha):
        return _t(self.qh(ha.cpu().numpy())[0])

    def enemy(self, h):
        return _t(self.en(h.cpu().numpy())[0])

    def style(self, h):
        return _t(self.st(h.cpu().numpy())[0])
