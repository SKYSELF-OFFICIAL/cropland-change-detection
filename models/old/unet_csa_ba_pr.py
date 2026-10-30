# models/unet_csa_ba_pr.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from .simple_unet import UNet, DoubleConv, Down, Up
from .unet_pr_plus import ExgEnhance, PRContext   # 直接复用你写的改进PR+

# -------------------------
# CSA 模块
# -------------------------
class ChannelSpatialAttention(nn.Module):
    def __init__(self, in_ch, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_ch, in_ch // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_ch // reduction, in_ch, bias=False),
            nn.Sigmoid()
        )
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
# BA+ 分支
# -------------------------
class BoundaryHead(nn.Module):
    def __init__(self, in_ch, mid_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, mid_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(mid_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(mid_ch, 1, 1)

    def forward(self, f_low, f_high):
        f_high_up = F.interpolate(f_high, size=f_low.shape[2:], mode='bilinear', align_corners=True)
        f = torch.cat([f_low, f_high_up], dim=1)
        f = self.relu(self.bn1(self.conv1(f)))
        edge = self.conv2(f)
        return edge

# -------------------------
# UNet_CSA_BA_PR 主体
# -------------------------
class UNet_CSA_BA_PR(nn.Module):
    """
    接口保持和 UNet_PR_PLUS 一致：
      UNet_CSA_BA_PR(in_channels=6, out_channels=1, bilinear=True, feat_ch=16)
    forward(x): x [B,6,H,W]
    输出: (mask, edge) 如果启用 BA+，否则 mask
    """
    def __init__(self, in_channels=6, out_channels=1, bilinear=True, feat_ch=16,
                 use_csa=True, use_ba_plus=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear
        self.feat_ch = feat_ch
        self.use_csa = use_csa
        self.use_ba_plus = use_ba_plus

        # 改进的 ΔExG 增强
        self.exg_enhance = ExgEnhance(feat_ch=feat_ch)

        # PR 多尺度上下文
        self.pr_context = PRContext(in_ch=in_channels, feat_ch=feat_ch, rates=(1,6,12))

        # 融合块 -> 输出 in_ch+1 (7)
        self.fuse_proj = nn.Sequential(
            nn.Conv2d(in_channels + 2*feat_ch, in_channels + 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels + 1),
            nn.ReLU(inplace=True)
        )
        self.fuse_gate = nn.Sequential(
            nn.Conv2d(in_channels + 2*feat_ch, in_channels + 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        # 手写的 UNet 编码器/解码器（因为要在 bottleneck 插入 CSA）
        self.inc = DoubleConv(in_channels + 1, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 512)

        if self.use_csa:
            self.csa = ChannelSpatialAttention(512)

        self.up1 = Up(1024, 256, bilinear)
        self.up2 = Up(512, 128, bilinear)
        self.up3 = Up(256, 64, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = nn.Conv2d(64, out_channels, 1)

        if self.use_ba_plus:
            self.ba_head = BoundaryHead(64+128, mid_ch=64)

    def forward(self, x):
        # ---------- 构造 ΔExG ----------
        R1, G1, B1 = x[:, 0], x[:, 1], x[:, 2]
        R2, G2, B2 = x[:, 3], x[:, 4], x[:, 5]
        exg1 = 2 * G1 - R1 - B1
        exg2 = 2 * G2 - R2 - B2
        delta_exg = (exg2 - exg1).unsqueeze(1)  # [B,1,H,W]

        # ---------- PR+ ----------
        exg_feat = self.exg_enhance(delta_exg)   # [B,feat_ch,H,W]
        pr_feat  = self.pr_context(x)            # [B,feat_ch,H,W]

        cat = torch.cat([x, exg_feat, pr_feat], dim=1)
        fused = self.fuse_proj(cat)
        gate  = self.fuse_gate(cat)

        orig_shortcut = torch.cat([x, delta_exg], dim=1)  # [B, in_ch+1, H, W]
        x_new = orig_shortcut * (1 - gate) + fused * gate

        # ---------- UNet ----------
        x1 = self.inc(x_new)   # 64
        x2 = self.down1(x1)    # 128
        x3 = self.down2(x2)    # 256
        x4 = self.down3(x3)    # 512
        x5 = self.down4(x4)    # 512

        if self.use_csa:
            x5 = self.csa(x5)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        mask = self.outc(x)

        if self.use_ba_plus:
            edge = self.ba_head(x1, x2)
            return mask, edge
        else:
            return mask

