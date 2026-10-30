import torch
import torch.nn as nn
import torch.nn.functional as F
from .simple_unet import DoubleConv, Down, Up

# -------------------------
# CSA 模块
# -------------------------
class ChannelSpatialAttention(nn.Module):
    def __init__(self, in_ch, reduction=16):
        super().__init__()
        # 通道注意力
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_ch, in_ch // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_ch // reduction, in_ch, bias=False),
            nn.Sigmoid()
        )
        # 空间注意力
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        # 通道注意力
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        x = x * y
        # 空间注意力
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        sa = torch.cat([avg_out, max_out], dim=1)
        sa = self.spatial(sa)
        return x * sa

# -------------------------
# PR+ 融合模块
# -------------------------
class PyramidPooling(nn.Module):
    def __init__(self, in_ch, out_ch, pool_sizes=(1, 2, 3, 6)):
        super().__init__()
        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(s),
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.ReLU(inplace=True)
            ) for s in pool_sizes
        ])
        self.bottleneck = nn.Conv2d(in_ch + len(pool_sizes)*out_ch, out_ch, 1, bias=False)

    def forward(self, x):
        h, w = x.size(2), x.size(3)
        priors = [F.interpolate(stage(x), size=(h, w), mode='bilinear', align_corners=True) for stage in self.stages]
        priors.append(x)
        out = torch.cat(priors, dim=1)
        return self.bottleneck(out)

# -------------------------
# BA+ 边界分支
# -------------------------
class BoundaryHead(nn.Module):
    def __init__(self, in_ch, mid_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, mid_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(mid_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(mid_ch, 1, 1)

    def forward(self, f_low, f_high):
        # 上采样高层特征到低层分辨率
        f_high_up = F.interpolate(f_high, size=f_low.shape[2:], mode='bilinear', align_corners=True)
        f = torch.cat([f_low, f_high_up], dim=1)
        f = self.relu(self.bn1(self.conv1(f)))
        edge = self.conv2(f)
        return edge


# -------------------------
# UNet Fusion 主体
# -------------------------
class UNet_FUSION(nn.Module):
    def __init__(self, in_channels=6, out_channels=1,
                 use_csa=True, use_pr_plus=False, use_ba_plus=False):
        super().__init__()
        self.use_csa = use_csa
        self.use_pr_plus = use_pr_plus
        self.use_ba_plus = use_ba_plus

        # 编码器
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 512)

        # Bottleneck 模块
        if self.use_csa:
            self.csa = ChannelSpatialAttention(512)
        if self.use_pr_plus:
            self.prp = PyramidPooling(512, 512)

        # 解码器
        self.up1 = Up(1024, 256)
        self.up2 = Up(512, 128)
        self.up3 = Up(256, 64)
        self.up4 = Up(128, 64)
        self.outc = nn.Conv2d(64, out_channels, 1)

        # BA+ 分支
        if self.use_ba_plus:
            self.ba_head = BoundaryHead(64+128, mid_ch=64)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)      # 64
        x2 = self.down1(x1)   # 128
        x3 = self.down2(x2)   # 256
        x4 = self.down3(x3)   # 512
        x5 = self.down4(x4)   # 512

        # Bottleneck
        if self.use_csa:
            x5 = self.csa(x5)
        if self.use_pr_plus:
            x5 = self.prp(x5)

        # Decoder
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        mask = self.outc(x)

        # BA+ 分支
        if self.use_ba_plus:
            edge = self.ba_head(x1, x2)   # 低层特征
            return mask, edge
        else:
            return mask

