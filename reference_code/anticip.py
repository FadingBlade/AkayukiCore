# REFERENCE CODE from docs/akayuki_design.md. Status: needs PyTorch
# anticip.py
import torch, torch.nn as nn, torch.nn.functional as F
ZONES = ["none", "head", "torso", "left_arm", "right_arm", "legs"]   # threatened body zone

def cbs(i, o, k, s): return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), nn.BatchNorm2d(o), nn.SiLU())

class Anticipator(nn.Module):
    def __init__(self, aux_dim=8, hid=128, emb=16):
        super().__init__()
        self.enc = nn.Sequential(cbs(3, 24, 5, 2), cbs(24, 48, 3, 2), cbs(48, 64, 3, 2), cbs(64, 96, 3, 2),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())          # 96x96 -> 96
        self.fuse = nn.Linear(96 + aux_dim, hid)
        self.gru = nn.GRU(hid, hid, batch_first=True)
        self.zone_head = nn.Linear(hid, len(ZONES))
        self.path_head = nn.Linear(hid, 2 * 9)                                # tip x,y at +0..+150 ms
        self.tti_head = nn.Linear(hid, 1)                                     # seconds, 0..1
        self.emb_head = nn.Linear(hid, emb)

    def forward(self, crops, aux, h=None):            # crops (B,T,3,96,96) uint8, aux (B,T,aux_dim)
        B, T = crops.shape[:2]
        z = self.enc(crops.flatten(0, 1).float() / 255).view(B, T, -1)
        x = F.silu(self.fuse(torch.cat([z, aux], -1)))
        out, h = self.gru(x, h)
        return (self.zone_head(out), self.path_head(out), torch.sigmoid(self.tti_head(out)).squeeze(-1),
                torch.tanh(self.emb_head(out)), h)
