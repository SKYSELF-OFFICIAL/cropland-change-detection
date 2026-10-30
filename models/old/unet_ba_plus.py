import torch
import torch.nn as nn
import torch.nn.functional as F
from .simple_unet import DoubleConv, Down, Up

# ---------------------------
# 轻量化 + 边界引导 注意力模块
# ---------------------------
class ChannelAttentionLite(nn.Module):
    """轻量化通道注意力 (用Conv代替FC层)"""
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttentionLite, self).__init__()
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
        out = avg_out + max_out
        return x * self.sigmoid(out)


class SpatialAttentionEdgeLite(nn.Module):
    """轻量化空间注意力 + 边界引导"""
    def __init__(self, kernel_size=3):
        super(SpatialAttentionEdgeLite, self).__init__()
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

        out = torch.cat([avg_out, max_out, edge_feat], dim=1)
        out = self.conv(out)
        return x * self.sigmoid(out)


class LBA_Module(nn.Module):
    """轻量化 边界感知 注意力模块"""
    def __init__(self, in_channels):
        super(LBA_Module, self).__init__()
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
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


# ---------------------------
# UNet_CSA_BA_PLUS_Gated
# ---------------------------
class UNet_CSA_BA_PLUS_Gated(nn.Module):
    def __init__(self, in_channels=6, out_channels=1, bilinear=True):
        super(UNet_CSA_BA_PLUS_Gated, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear

        self.inc = DoubleConv(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        # 编码阶段的 BA 模块
        self.ba1 = LBA_Module(128)
        self.ba2 = LBA_Module(256)
        self.ba3 = LBA_Module(512)
        self.ba4 = LBA_Module(1024 // factor)

        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)

        # 输出层
        self.outc = OutConv(64, out_channels)   # 主预测
        self.edge_out = OutConv(64, 1)          # 边界预测

        # 新增：最后一层 BA 模块 (匹配 64 通道)
        self.ba_out = LBA_Module(64)

    def forward(self, x):
        # 编码器
        x1 = self.inc(x)
        x2 = self.down1(x1); x2 = self.ba1(x2)
        x3 = self.down2(x2); x3 = self.ba2(x3)
        x4 = self.down3(x3); x4 = self.ba3(x4)
        x5 = self.down4(x4); x5 = self.ba4(x5)

        # 解码器
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # 边界预测
        edge_logits = self.edge_out(x)
        edge_sigmoid = torch.sigmoid(edge_logits)

        # 最后一层特征再做一次边界引导 (ba_out，64通道)
        x = self.ba_out(x, edge_map=edge_sigmoid)

        logits = self.outc(x)
        return logits, edge_logits


# ---------------------------
# 测试
# ---------------------------
if __name__ == "__main__":
    model = UNet_CSA_BA_PLUS_Gated(in_channels=6, out_channels=1)
    x = torch.randn(2, 6, 256, 256)  # (batch, in_channels, H, W)
    y, edge = model(x)
    print("logits:", y.shape, "edge:", edge.shape)
