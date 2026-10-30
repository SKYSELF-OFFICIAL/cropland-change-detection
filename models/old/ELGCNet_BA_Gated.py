import torch
import torch.nn as nn
import torch.nn.functional as F
from .simple_unet import DoubleConv, Down, Up


# =========================
# Attention Modules
# =========================

class ChannelAttentionLite(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        hidden = max(in_channels // reduction, 1)
        self.fc1 = nn.Conv2d(in_channels, hidden, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, in_channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=(2, 3), keepdim=True)
        max_out = torch.max(torch.max(x, dim=2, keepdim=True)[0], dim=3, keepdim=True)[0]
        attn = self.fc2(self.relu(self.fc1(avg_out))) + \
               self.fc2(self.relu(self.fc1(max_out)))
        return x * self.sigmoid(attn) + x


class SpatialAttentionEdgeLite(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(3, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, edge_map=None):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        if edge_map is None:
            edge_feat = torch.zeros_like(avg_out)
        else:
            if edge_map.shape[2:] != avg_out.shape[2:]:
                edge_feat = F.interpolate(edge_map, size=avg_out.shape[2:], mode="bilinear", align_corners=False)
            else:
                edge_feat = edge_map

        attn = self.sigmoid(self.conv(torch.cat([avg_out, max_out, edge_feat], dim=1)))
        return x * attn + x


class LBA_Module(nn.Module):
    """Lightweight Balanced Attention = CA + SA(edge-aware)"""
    def __init__(self, in_channels):
        super().__init__()
        self.ca = ChannelAttentionLite(in_channels)
        self.sa = SpatialAttentionEdgeLite(kernel_size=3)

    def forward(self, x, edge_map=None):
        x = self.ca(x)
        x = self.sa(x, edge_map=edge_map)
        return x


# =========================
# Gated Fusion
# =========================

class GatedFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, f1, f2):
        g = self.gate(torch.cat([f1, f2], dim=1))
        return f1 * g + f2 * (1 - g)


# =========================
# Edge Head
# =========================

class EdgeHead(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, 1, 1)
        )

    def forward(self, x):
        return self.block(x)


# =========================
# ELGCNet_BA_Gated
# =========================

class ELGCNet_BA_Gated(nn.Module):
    """
    ✔ 输入:  (B,6,H,W)  -> 自动拆成 x1,x2
    ✔ 输出:  seg_logits, edge_logits
    ✔ 接口完全兼容 UNet_CSA_BA_PLUS_Gated + unified_loss
    """
    def __init__(self, in_channels=6, out_channels=1, bilinear=True):
        super().__init__()
        assert in_channels % 2 == 0
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear

        c = in_channels // 2  # 每时相通道数（一般=3）

        # ========== Siam Encoder ==========
        self.inc = DoubleConv(c, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        # ========== BA modules ==========
        self.ba1 = LBA_Module(128)
        self.ba2 = LBA_Module(256)
        self.ba3 = LBA_Module(512)
        self.ba4 = LBA_Module(1024 // factor)

        # ========== Gated fusion ==========
        self.gate1 = GatedFusion(64)
        self.gate2 = GatedFusion(128)
        self.gate3 = GatedFusion(256)
        self.gate4 = GatedFusion(512)
        self.gate5 = GatedFusion(1024 // factor)

        # ========== Decoder ==========
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)

        self.outc = nn.Conv2d(64, out_channels, 1)

        # ========== Edge ==========
        self.edge_head = EdgeHead(64)
        self.ba_out = LBA_Module(64)

    # ---------- Siam Encoder ----------
    def encode(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x2 = self.ba1(x2)

        x3 = self.down2(x2)
        x3 = self.ba2(x3)

        x4 = self.down3(x3)
        x4 = self.ba3(x4)

        x5 = self.down4(x4)
        x5 = self.ba4(x5)

        return x1, x2, x3, x4, x5

    # ---------- Forward ----------
    def forward(self, x):
        # ✅ 完全对齐你现在工程：model(imgs)，imgs 是 (B,6,H,W)
        assert isinstance(x, torch.Tensor) and x.dim() == 4 and x.shape[1] == self.in_channels, \
            f"Expected input shape (B,{self.in_channels},H,W), got {x.shape}"

        c = x.shape[1] // 2
        x1, x2 = x[:, :c], x[:, c:]

        f1_1, f2_1, f3_1, f4_1, f5_1 = self.encode(x1)
        f1_2, f2_2, f3_2, f4_2, f5_2 = self.encode(x2)

        # ========== Gated fusion ==========
        f1 = self.gate1(f1_1, f1_2)
        f2 = self.gate2(f2_1, f2_2)
        f3 = self.gate3(f3_1, f3_2)
        f4 = self.gate4(f4_1, f4_2)
        f5 = self.gate5(f5_1, f5_2)

        # ========== Decoder ==========
        x = self.up1(f5, f4)
        x = self.up2(x, f3)
        x = self.up3(x, f2)
        x = self.up4(x, f1)

        # ========== Edge ==========
        edge_logits = self.edge_head(x)
        edge_prob = torch.sigmoid(edge_logits)

        x = self.ba_out(x, edge_map=edge_prob)
        logits = self.outc(x)

        return logits, edge_logits


# =========================
# Local Test
# =========================
if __name__ == "__main__":
    model = ELGCNet_BA_Gated(in_channels=6, out_channels=1)
    x = torch.randn(2, 6, 256, 256)
    y, e = model(x)
    print("logits:", y.shape, "edge:", e.shape)
