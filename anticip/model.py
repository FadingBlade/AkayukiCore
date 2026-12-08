"""The Anticipator (design 5.1): per-frame image encoder + GRU, five heads.

    zone  [B, T, 6]   logits over ZONES (none, head, torso, left_arm, right_arm, legs)
    path  [B, T, 18]  opponent tip x, y at +0..150 ms (9 points), relative to its chest, in crop sides
    tti   [B, T]      seconds to contact, 0..1 (sigmoid)
    miss  [B, T]      logit: this swing will end with no contact (5.5 miss recall)
    emb   [B, T, 16]  style summary for the policy (tanh), no loss of its own here
cond (optional, cond_dim > 0): your style + the opponent's sword (anticip/blades.py), FiLM on the GRU input
    h     GRU state, carried frame to frame live (reset after 30 frames with no enemy, 5.4)

Encoders (the one-off comparison of 5.3 / 0c):
    cnn        the 5.1 CNN from scratch, ~16 M multiply-adds per 96x96 frame
    resnet18   torchvision ResNet-18 (ImageNet weights with pretrained=True), all layers trained
    mobilenet  torchvision MobileNetV3-Small (ImageNet weights with pretrained=True), early layers frozen
    dinov2     frozen facebook/dinov2-small: the 384-number embeddings are computed ONCE and cached
               (14.5 / 14.7), so this model takes embeddings [B, T, 384] instead of crops
Aux inputs [B, T, AUX_DIM] (common.AUX_COLS): opponent box / chest offset, tip and hilt vs chest,
opponent poise and stagger (Prompt 4), and the two "reader ok" flags.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from anticip.common import AUX_DIM, PATH_STEPS, ZONES

ENCODERS = ("cnn", "resnet18", "mobilenet", "dinov2")
DINO_DIM = 384
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


def cbs(i, o, k, s):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.SiLU())


class CNNEncoder(nn.Module):
    """design 5.1, from scratch: 96x96 -> 96"""
    out_dim = 96
    imagenet = False

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(cbs(3, 24, 5, 2), cbs(24, 48, 3, 2), cbs(48, 64, 3, 2), cbs(64, 96, 3, 2),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.net(x)


class TorchvisionEncoder(nn.Module):
    imagenet = True

    def __init__(self, name, pretrained=False, freeze_early=False):
        super().__init__()
        import torchvision.models as tvm
        if name == "resnet18":
            m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
            m.fc = nn.Identity()
            self.out_dim = 512
        elif name == "mobilenet":
            m = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
            m.classifier = nn.Identity()
            self.out_dim = 576
            if freeze_early:                                # 5.3: "MobileNetV3-Small with the early layers frozen"
                for p in m.features[:4].parameters():
                    p.requires_grad_(False)
        else:
            raise ValueError(name)
        self.net = m

    def forward(self, x):
        return self.net(x)


class EmbeddingEncoder(nn.Module):
    """frozen DINOv2 embeddings (precomputed) -> 96"""
    out_dim = 96
    imagenet = False

    def __init__(self, in_dim=DINO_DIM):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, 96), nn.SiLU())

    def forward(self, x):
        return self.net(x)


def make_encoder(name, pretrained=False):
    if name == "cnn":
        return CNNEncoder()
    if name in ("resnet18", "mobilenet"):
        return TorchvisionEncoder(name, pretrained, freeze_early=(name == "mobilenet"))
    if name == "dinov2":
        return EmbeddingEncoder()
    raise ValueError(f"encoder {name!r}: one of {ENCODERS}")


class Anticipator(nn.Module):
    def __init__(self, encoder="cnn", aux_dim=AUX_DIM, hid=128, emb=16, pretrained=False, aux_hid=32,
                 cond_dim=0, cond_hid=16, cond_heads=False):
        super().__init__()
        self.encoder_name = encoder
        self.cond_dim = cond_dim
        # cond_heads: one zone / path / tti / miss head per opponent sword, mixed by the sword's probability
        # (a shared body with a head per sword; "unknown" has its own head, trained by --cond-drop)
        self.n_heads = cond_dim // 2 if (cond_dim and cond_heads) else 1
        self.takes_embeddings = encoder == "dinov2"
        self.enc = make_encoder(encoder, pretrained)
        if getattr(self.enc, "imagenet", False):
            self.register_buffer("mean", torch.tensor(IMNET_MEAN).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("std", torch.tensor(IMNET_STD).view(1, 3, 1, 1), persistent=False)
        # the aux numbers get their own small layer, and the heads see them directly as well as through the
        # GRU: on synthetic data the miss head ignored a range signal it could only reach through the
        # 96-number image features (anticip.md, "changes from 5.1")
        self.aux_proj = nn.Sequential(nn.Linear(aux_dim, aux_hid), nn.SiLU())
        # aux standardisation (per column, from the training frames; set_aux_stats). Saved with the weights,
        # so live inference scales the same way. Without it the small range signal (std 0.14) trained too slowly.
        self.register_buffer("aux_mean", torch.zeros(aux_dim))
        self.register_buffer("aux_std", torch.ones(aux_dim))
        self.fuse = nn.Linear(self.enc.out_dim + aux_hid, hid)
        self.gru = nn.GRU(hid, hid, batch_first=True)
        head_in = hid + aux_hid
        # sword / style conditioning (anticip/blades.py; train.py --cond). cond_dim=0 builds exactly the old
        # model, so old model.pt files load and give the same outputs. With it: a small embedding of
        # [your style one-hot, opponent sword probabilities] scales and shifts the GRU's input (FiLM, starts
        # as the identity) and goes to the heads, so one net keeps a separate "reading" per sword instead
        # of averaging them, while still sharing everything it learns about bodies, blades and range.
        if cond_dim:
            self.cond_proj = nn.Sequential(nn.Linear(cond_dim, cond_hid), nn.SiLU())
            self.film = nn.Linear(cond_hid, 2 * hid)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
            head_in += cond_hid
        nh = self.n_heads
        self.zone_head = nn.Linear(head_in, len(ZONES) * nh)
        self.path_head = nn.Linear(head_in, 2 * PATH_STEPS * nh)
        self.tti_head = nn.Linear(head_in, nh)
        self.miss_head = nn.Linear(head_in, nh)
        self.emb_head = nn.Linear(head_in, emb)

    @torch.no_grad()
    def set_aux_stats(self, aux):
        """aux [N, aux_dim] training frames -> per-column mean / std (constant columns keep std 1)"""
        aux = aux.float()
        self.aux_mean.copy_(aux.mean(0))
        sd = aux.std(0)
        self.aux_std.copy_(torch.where(sd > 1e-4, sd, torch.ones_like(sd)))

    def encode(self, x):
        """crops uint8 [N, 3, 96, 96] (or float 0..1), or embeddings [N, 384] -> [N, out_dim]"""
        if self.takes_embeddings:
            return self.enc(x.float())
        x = x.float() / 255 if x.dtype == torch.uint8 else x
        if hasattr(self, "mean"):
            x = (x - self.mean) / self.std
        return self.enc(x.contiguous(memory_format=torch.channels_last))

    def forward(self, x, aux, h=None, cond=None):
        """x: crops [B, T, 3, 96, 96] or embeddings [B, T, 384]; aux [B, T, aux_dim];
        cond [B, T, cond_dim] (only for a cond model; None there = sword and style unknown)"""
        B, T = x.shape[:2]
        z = self.encode(x.flatten(0, 1)).view(B, T, -1)
        a = self.aux_proj((aux.float() - self.aux_mean) / self.aux_std)
        f = F.silu(self.fuse(torch.cat([z.float(), a], -1)))
        if self.cond_dim:
            if cond is None:
                cond = unknown_cond(B, T, self.cond_dim, f.device)
            c = self.cond_proj(cond.float())
            g, b = self.film(c).chunk(2, -1)
            f = f * (1 + g) + b
        out, h = self.gru(f, h)
        out = torch.cat([out, a, c] if self.cond_dim else [out, a], -1)
        if self.n_heads > 1:
            w = cond[..., self.cond_dim // 2:].float()                  # opponent sword probabilities [B, T, NB]
            mix = lambda y: torch.einsum("btkd,btk->btd", y.view(B, T, self.n_heads, -1), w.to(y.dtype))
            zone, path, tti, miss = (mix(hd(out)) for hd in (self.zone_head, self.path_head, self.tti_head,
                                                              self.miss_head))
        else:
            zone, path, tti, miss = self.zone_head(out), self.path_head(out), self.tti_head(out), self.miss_head(out)
        return {"zone": zone, "path": path, "tti": torch.sigmoid(tti).squeeze(-1), "miss": miss.squeeze(-1),
                "emb": torch.tanh(self.emb_head(out)), "h": h}


def unknown_cond(B, T, cond_dim, device):
    """both one-hots on "unknown" (index 0 of each half; anticip/blades.py cond_vector)"""
    c = torch.zeros(B, T, cond_dim, device=device)
    c[..., 0] = 1
    c[..., cond_dim // 2] = 1
    return c


@torch.inference_mode()
def dino_embed(frames_uint8, pretrained=False, batch=256, device="cuda", post=print):
    """frames [F, 96, 96, 3] RGB uint8 (numpy / memmap) -> [F, 384] float16 CLS embeddings of a FROZEN
    DINOv2-S. pretrained=False uses random weights (pipeline test only; no download)."""
    import numpy as np
    from transformers import Dinov2Config, Dinov2Model
    if pretrained:
        enc = Dinov2Model.from_pretrained("facebook/dinov2-small")
    else:
        post("  DINOv2-S with RANDOM weights (no download): the pipeline runs, the embeddings mean nothing")
        torch.manual_seed(0)
        enc = Dinov2Model(Dinov2Config(hidden_size=384, num_hidden_layers=12, num_attention_heads=6,
                                       intermediate_size=1536, patch_size=14, image_size=518))
    half = torch.device(device).type == "cuda"
    enc = enc.to(device).eval()
    enc = enc.half() if half else enc
    mean = torch.tensor(IMNET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMNET_STD, device=device).view(1, 3, 1, 1)
    out = np.zeros((len(frames_uint8), DINO_DIM), np.float16)
    for i in range(0, len(frames_uint8), batch):
        x = torch.from_numpy(np.ascontiguousarray(frames_uint8[i:i + batch])).to(device)
        x = x.permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=224, mode="bilinear", align_corners=False, antialias=True)   # 16x16 patches
        x = (x - mean) / std
        x = x.half() if half else x
        out[i:i + len(x)] = enc(pixel_values=x).pooler_output.float().cpu().numpy()
    return out
