"""The Anticipator (design 5.1): per-frame image encoder + GRU, five heads.

    zone  [B, T, 6]   logits over ZONES (none, head, torso, left_arm, right_arm, legs)
    path  [B, T, 18]  opponent tip x, y at +0..150 ms (9 points), relative to its chest, in crop sides
    tti   [B, T]      seconds to contact, 0..1 (sigmoid)
    miss  [B, T]      logit: this swing will end with no contact (5.5 miss recall)
    emb   [B, T, 16]  style summary for the policy (tanh), no loss of its own here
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
    def __init__(self, encoder="cnn", aux_dim=AUX_DIM, hid=128, emb=16, pretrained=False):
        super().__init__()
        self.encoder_name = encoder
        self.takes_embeddings = encoder == "dinov2"
        self.enc = make_encoder(encoder, pretrained)
        if getattr(self.enc, "imagenet", False):
            self.register_buffer("mean", torch.tensor(IMNET_MEAN).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("std", torch.tensor(IMNET_STD).view(1, 3, 1, 1), persistent=False)
        self.fuse = nn.Linear(self.enc.out_dim + aux_dim, hid)
        self.gru = nn.GRU(hid, hid, batch_first=True)
        self.zone_head = nn.Linear(hid, len(ZONES))
        self.path_head = nn.Linear(hid, 2 * PATH_STEPS)
        self.tti_head = nn.Linear(hid, 1)
        self.miss_head = nn.Linear(hid, 1)
        self.emb_head = nn.Linear(hid, emb)

    def encode(self, x):
        """crops uint8 [N, 3, 96, 96] (or float 0..1), or embeddings [N, 384] -> [N, out_dim]"""
        if self.takes_embeddings:
            return self.enc(x.float())
        x = x.float() / 255 if x.dtype == torch.uint8 else x
        if hasattr(self, "mean"):
            x = (x - self.mean) / self.std
        return self.enc(x.contiguous(memory_format=torch.channels_last))

    def forward(self, x, aux, h=None):
        """x: crops [B, T, 3, 96, 96] or embeddings [B, T, 384]; aux [B, T, aux_dim]"""
        B, T = x.shape[:2]
        z = self.encode(x.flatten(0, 1)).view(B, T, -1)
        f = F.silu(self.fuse(torch.cat([z.float(), aux.float()], -1)))
        out, h = self.gru(f, h)
        return {"zone": self.zone_head(out), "path": self.path_head(out),
                "tti": torch.sigmoid(self.tti_head(out)).squeeze(-1), "miss": self.miss_head(out).squeeze(-1),
                "emb": torch.tanh(self.emb_head(out)), "h": h}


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
    enc = enc.to(device).eval().half()
    mean = torch.tensor(IMNET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMNET_STD, device=device).view(1, 3, 1, 1)
    out = np.zeros((len(frames_uint8), DINO_DIM), np.float16)
    for i in range(0, len(frames_uint8), batch):
        x = torch.from_numpy(np.ascontiguousarray(frames_uint8[i:i + batch])).to(device)
        x = x.permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, size=224, mode="bilinear", align_corners=False, antialias=True)   # 16x16 patches
        x = ((x - mean) / std).half()
        out[i:i + len(x)] = enc(pixel_values=x).pooler_output.float().cpu().numpy()
    return out
