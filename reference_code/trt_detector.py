# REFERENCE CODE from docs/akayuki_design.md. Status: needs TensorRT 10 + GPU; NOT run
# trt_detector.py  (TensorRT 10 Python API + PyTorch for GPU buffers)
import json, numpy as np, tensorrt as trt, torch

class TRTDetector:
    def __init__(self, engine_path, size=640, conf=0.30, use_graph=True):
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            data = f.read()
        try:                                   # Ultralytics prepends a metadata header
            n = int.from_bytes(data[:4], "little"); json.loads(data[4:4 + n]); data = data[4 + n:]
        except Exception:
            pass                               # plain TensorRT engine
        self.engine = trt.Runtime(logger).deserialize_cuda_engine(data)
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.size, self.conf = size, conf
        self.buf = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = torch.float16 if self.engine.get_tensor_dtype(name) == trt.DataType.HALF else torch.float32
            self.buf[name] = torch.empty(shape, dtype=dtype, device="cuda")
            self.ctx.set_tensor_address(name, self.buf[name].data_ptr())
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT: self.inp = name
            else: self.out = name
        print("engine I/O:", {k: tuple(v.shape) for k, v in self.buf.items()})   # check the layout once
        self.host = torch.empty((size, size, 3), dtype=torch.uint8).pin_memory()
        self.dev = torch.empty((size, size, 3), dtype=torch.uint8, device="cuda")
        self.graph = None
        if use_graph:
            try:
                with torch.cuda.stream(self.stream):
                    for _ in range(3): self._enqueue()          # warm-up before capture
                    self.stream.synchronize()
                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph, stream=self.stream):
                        self._enqueue()
            except Exception as e:
                print("CUDA graph capture failed, running without it:", e); self.graph = None

    def _enqueue(self):
        x = self.dev.permute(2, 0, 1).flip(0)               # HWC BGR -> CHW RGB, on the GPU
        self.buf[self.inp][0].copy_(x.to(self.buf[self.inp].dtype).div_(255))
        self.ctx.execute_async_v3(self.stream.cuda_stream)

    def __call__(self, crop_bgr: np.ndarray):
        """crop_bgr: uint8 (size, size, 3) from the capture thread. Returns a small numpy array of rows."""
        self.host.numpy()[:] = crop_bgr                     # one CPU copy into pinned memory
        with torch.cuda.stream(self.stream):
            self.dev.copy_(self.host, non_blocking=True)    # one upload
            if self.graph is not None: self.graph.replay()
            else: self._enqueue()
            out = self.buf[self.out][0]
            keep = out[out[:, 4] > self.conf]               # filter on the GPU (YOLO26 end-to-end: one row per detection)
            rows = keep.float().cpu()                       # only the small result comes back
        return rows.numpy()
