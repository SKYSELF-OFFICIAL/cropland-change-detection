# models/unet_pr_plus.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from .simple_unet import UNet

# ---------------- helper blocks ----------------
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1, dilation=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=kernel_size, padding=padding,
                            dilation=dilation, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.act = nn.ReLU(inplace=True)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        x = self.dw(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.pw(x)
        x = self.bn2(x)
        return x

class SEBlock(nn.Module):
    def __init__(self, in_ch, reduction=4):
        super().__init__()
        mid = max(in_ch // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_ch, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, in_ch, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

# ---------------- ExG enhancement (improved) ----------------
class ExgEnhance(nn.Module):
    """
    输入: ΔExG [B,1,H,W]
    输出: feat [B, feat_ch, H, W]
    """
    def __init__(self, feat_ch=16):
        super().__init__()
        self.conv_in = nn.Conv2d(1, feat_ch, 3, padding=1, bias=False)
        self.bn_in = nn.BatchNorm2d(feat_ch)
        # 一个小的深度可分离堆栈
        self.block = nn.Sequential(
            DepthwiseSeparableConv(feat_ch, feat_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            DepthwiseSeparableConv(feat_ch, feat_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.se = SEBlock(feat_ch, reduction=4)
        # residual gating to stabilize fusion
        self.gate = nn.Sequential(
            nn.Conv2d(feat_ch, feat_ch, 1, bias=False),
            nn.BatchNorm2d(feat_ch),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [B,1,H,W]
        x0 = F.relu(self.bn_in(self.conv_in(x)))
        h = self.block(x0)
        h = self.se(h)
        g = self.gate(h)
        out = x0 + h * g  # residual with gating
        return out

# ---------------- Lightweight PR context (ASPP + pooled global) ----------------
class PRContext(nn.Module):
    """
    轻量 ASPP + 全局池化混合，输出 feat_ch channels
    输入: orig [B, in_ch, H, W]
    输出: [B, feat_ch, H, W]
    """
    def __init__(self, in_ch, feat_ch=16, rates=(1,6,12)):
        super().__init__()
        self.feat_ch = feat_ch
        # ASPP branches (use depthwise separable to reduce cost)
        self.branches = nn.ModuleList()
        for r in rates:
            self.branches.append(
                nn.Sequential(
                    DepthwiseSeparableConv(in_ch, feat_ch, kernel_size=3, padding=r, dilation=r),
                    nn.ReLU(inplace=True)
                )
            )
        # small global pool branch
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, feat_ch, 1, bias=False),
            nn.ReLU(inplace=True)
        )
        # fuse
        total = len(rates) * feat_ch + feat_ch
        self.project = nn.Sequential(
            nn.Conv2d(total, feat_ch, 1, bias=False),
            nn.BatchNorm2d(feat_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        h, w = x.shape[2:]
        aspp_feats = [b(x) for b in self.branches]
        gp = self.global_pool(x)
        gp = F.interpolate(gp, size=(h,w), mode='bilinear', align_corners=True)
        feats = torch.cat(aspp_feats + [gp], dim=1)
        return self.project(feats)

# ---------------- UNet_PR_PLUS (改进版，接口不变) ----------------
class UNet_PR_PLUS(nn.Module):
    """
    保持接口：
      UNet_PR_PLUS(in_channels=6, out_channels=1, bilinear=True)
    forward(x): x [B,6,H,W] -> returns same as original: self.unet(x_new)
    """
    def __init__(self, in_channels=6, out_channels=1, bilinear=True, feat_ch=16):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear
        self.feat_ch = feat_ch

        # 基础 UNet，输入通道仍然是 in_channels + 1
        self.unet = UNet(in_channels + 1, out_channels, bilinear)

        # 改进的 ΔExG 增强
        self.exg_enhance = ExgEnhance(feat_ch=feat_ch)

        # PR 多尺度上下文（作用于原始 6 通道）
        self.pr_context = PRContext(in_ch=in_channels, feat_ch=feat_ch, rates=(1,6,12))

        # 融合块：将原始 6 通道与两个 feat (each feat_ch) 融合为 in_channels+1 (7) 通道
        # 采用 residual gating 融合: x_new = conv1x1([orig, exg_feat, pr_feat]) -> (in_ch + 1)
        self.fuse_proj = nn.Sequential(
            nn.Conv2d(in_channels + 2*feat_ch, in_channels + 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels + 1),
            nn.ReLU(inplace=True)
        )
        # 额外的门控分支，给融合结果一个残差权重
        self.fuse_gate = nn.Sequential(
            nn.Conv2d(in_channels + 2*feat_ch, in_channels + 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        x: [B,6,H,W]
        returns: self.unet(x_new)  # x_new shape [B,7,H,W]
        """
        # compute ΔExG (same as before)
        R1, G1, B1 = x[:, 0], x[:, 1], x[:, 2]
        R2, G2, B2 = x[:, 3], x[:, 4], x[:, 5]
        exg1 = 2 * G1 - R1 - B1
        exg2 = 2 * G2 - R2 - B2
        delta_exg = (exg2 - exg1).unsqueeze(1)  # [B,1,H,W]

        # enhanced exg features
        exg_feat = self.exg_enhance(delta_exg)  # [B,feat_ch,H,W]

        # PR context from original 6 channels
        pr_feat = self.pr_context(x)            # [B,feat_ch,H,W]

        # concat orig + exg_feat + pr_feat
        cat = torch.cat([x, exg_feat, pr_feat], dim=1)  # [B, 6 + 2*feat_ch, H, W]

        fused = self.fuse_proj(cat)  # [B, in_ch+1, H, W]  (==7)
        gate = self.fuse_gate(cat)   # [B, in_ch+1, H, W] values in (0,1)

        # residual-style fusion: combine original shortcut with fused (stabilizes training)
        # original shortcut: compress original x -> first in_ch channels + delta_exg (to match shape)
        # build original_shortcut: use a simple mapping: take first in_ch channels and delta_exg as last channel
        orig_shortcut = torch.cat([x, delta_exg], dim=1)  # [B, in_ch+1, H, W]

        x_new = orig_shortcut * (1 - gate) + fused * gate  # convex combination

        return self.unet(x_new)

