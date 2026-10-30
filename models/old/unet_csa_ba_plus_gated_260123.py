import torch
import torch.nn as nn
import torch.nn.functional as F
from .simple_unet import DoubleConv, Down, Up

# ---------------------------
# Channel Attention Lite (带 residual)
# ---------------------------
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
        return x * self.sigmoid(attn) + x   # ✅ residual


# ---------------------------
# Spatial Attention with Edge (带 residual gate)
# ---------------------------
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
        return x * attn + x   # ✅ residual


# ---------------------------
# LBA Module = CA + Edge-SA (稳定版)
# ---------------------------
class LBA_Module(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.ca = ChannelAttentionLite(in_channels)
        self.sa = SpatialAttentionEdgeLite(kernel_size=3)

    def forward(self, x, edge_map=None):
        x = self.ca(x)
        x = self.sa(x, edge_map=edge_map)
        return x


# ---------------------------
# 输出层
# ---------------------------
class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


# ---------------------------
# 更强的 Edge Head（2-layer conv）
# ---------------------------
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


# ---------------------------
# UNet_CSA_BA_PLUS_Gated (稳定增强版)
# ---------------------------
class UNet_CSA_BA_PLUS_Gated(nn.Module):
    def __init__(self, in_channels=6, out_channels=1, bilinear=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear

        self.inc = DoubleConv(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        # 编码阶段 BA
        self.ba1 = LBA_Module(128)
        self.ba2 = LBA_Module(256)
        self.ba3 = LBA_Module(512)
        self.ba4 = LBA_Module(1024 // factor)

        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)

        # 主输出
        self.outc = OutConv(64, out_channels)

        # ✅ 更强 edge 分支
        self.edge_head = EdgeHead(64)

        # 输出前 BA（稳定 gate）
        self.ba_out = LBA_Module(64)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1); x2 = self.ba1(x2)
        x3 = self.down2(x2); x3 = self.ba2(x3)
        x4 = self.down3(x3); x4 = self.ba3(x4)
        x5 = self.down4(x4); x5 = self.ba4(x5)

        # Decoder
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # Edge prediction
        edge_logits = self.edge_head(x)
        edge_prob = torch.sigmoid(edge_logits)

        # Edge-guided refinement (residual-safe)
        x = self.ba_out(x, edge_map=edge_prob)

        logits = self.outc(x)
        return logits, edge_logits


# ---------------------------
# Test
# ---------------------------
if __name__ == "__main__":
    model = UNet_CSA_BA_PLUS_Gated(in_channels=6, out_channels=1)
    x = torch.randn(2, 6, 256, 256)
    y, edge = model(x)
    print("logits:", y.shape, "edge:", edge.shape)
