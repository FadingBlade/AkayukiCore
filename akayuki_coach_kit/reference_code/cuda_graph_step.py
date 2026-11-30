# REFERENCE CODE from docs/akayuki_design.md. Status: reference snippet from the design doc
import torch
net = Anticipator().cuda().eval().half()
static_crop = torch.zeros(1, 1, 3, 96, 96, device="cuda", dtype=torch.uint8)
static_aux = torch.zeros(1, 1, 8, device="cuda", dtype=torch.half)
static_h = torch.zeros(1, 1, 128, device="cuda", dtype=torch.half)

with torch.inference_mode():
    for _ in range(3): net(static_crop, static_aux, static_h)          # warm-up
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        zone, path, tti, emb, h_out = net(static_crop, static_aux, static_h)

def step(crop_u8, aux):
    static_crop.copy_(crop_u8, non_blocking=True)
    static_aux.copy_(aux, non_blocking=True)
    g.replay()
    static_h.copy_(h_out)                  # carry the GRU state to the next frame
    return zone, tti, emb

def reset_state():                         # enemy lost for 30 frames, or a new round
    static_h.zero_()
