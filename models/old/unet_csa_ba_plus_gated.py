import torch
import torch.nn as nn
import torch.nn.functional as F
from .simple_unet import DoubleConv, Down, Up

# ---------------------------
# Channel Attention Lite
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
        avg_out = self.fc2(self.relu(self.fc1(avg_out)))
        max_out = self.fc2(self.relu(self.fc1(max_out)))
        return x * self.sigmoid(avg_out + max_out)


# ---------------------------
# Boundary Gate (轻量边界调制模块)
# ---------------------------
class BoundaryGate(nn.Module):
    """
    用 edge map 生成 gate，对 skip feature 做轻量调制
    不参与 encoder，不反向污染主干语义流
    """
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(1, channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, edge_map):
        if edge_map.shape[2:] != x.shape[2:]:
            edge_map = F.interpolate(edge_map, size=x.shape[2:], mode="bilinear", align_corners=False)
        gate = self.sigmoid(self.conv(edge_map))
        return x * gate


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
# UNet_CSA_BA_PLUS_Gated (Stable Paper Version)
# ---------------------------
class UNet_CSA_BA_PLUS_Gated(nn.Module):
    """
    ✔ Channel Attention (Encoder)
    ✔ Boundary Auxiliary Head
    ✔ Boundary-Gated Skip Connections
    ✔ Single main segmentation head
    ✂ No encoder spatial attention
    ✂ No edge-guided feature feedback loop
    """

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

        # Channel Attention only (和 no_edge 保持一致)
        self.ca1 = ChannelAttentionLite(128)
        self.ca2 = ChannelAttentionLite(256)
        self.ca3 = ChannelAttentionLite(512)
        self.ca4 = ChannelAttentionLite(1024 // factor)

        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)

        # Boundary gate for skip features
        self.bg1 = BoundaryGate(512)
        self.bg2 = BoundaryGate(256)
        self.bg3 = BoundaryGate(128)
        self.bg4 = BoundaryGate(64)

        # Outputs
        self.outc = OutConv(64, out_channels)   # 主预测
        self.edge_out = OutConv(64, 1)          # 边界辅助头

    def forward(self, x):
        # -------- Encoder --------
        x1 = self.inc(x)
        x2 = self.down1(x1); x2 = self.ca1(x2)
        x3 = self.down2(x2); x3 = self.ca2(x3)
        x4 = self.down3(x3); x4 = self.ca3(x4)
        x5 = self.down4(x4); x5 = self.ca4(x5)

        # -------- Decoder --------
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # -------- Edge Head --------
        edge_logits = self.edge_out(x)
        edge_prob = torch.sigmoid(edge_logits)

        # -------- Boundary-Gated Skip Refinement (轻量后调制) --------
        x = self.bg4(x, edge_prob)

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
