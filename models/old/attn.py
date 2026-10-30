# models/attn.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# -------- 1) CBAM: 通道注意 + 空间注意（轻量级） --------
class ChannelAttention(nn.Module):
    def __init__(self, in_ch, ratio=16):
        super().__init__()
        hidden = max(in_ch // ratio, 4)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_ch, 1, bias=False)
        )

    def forward(self, x):
        avg = F.adaptive_avg_pool2d(x, 1)
        mx  = F.adaptive_max_pool2d(x, 1)
        w = torch.sigmoid(self.mlp(avg) + self.mlp(mx))
        return x * w

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx  = torch.max(x, dim=1, keepdim=True)[0]
        att = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
        return x * att

class CBAM(nn.Module):
    def __init__(self, in_ch, ratio=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_ch, ratio)
        self.sa = SpatialAttention(kernel_size)
    def forward(self, x):
        return self.sa(self.ca(x))

# -------- 2) Cross-Temporal Gated Attention (CTGA) --------
# 用于 t1/t2 特征的轻量交互（适合多个尺度上插）
class CTGA(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        # 输入 [f1, f2, |f2-f1|] -> 1x1 conv 生成门，避免计算量暴涨
        self.gate = nn.Sequential(
            nn.Conv2d(in_ch * 3, in_ch, 1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, in_ch, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, f1, f2):
        diff = torch.abs(f2 - f1)
        g = self.gate(torch.cat([f1, f2, diff], dim=1))
        # 交互融合：让 f2 接受来自 f1 的引导，反之同理
        f2_ = f2 * g + f1 * (1 - g)
        f1_ = f1 * (1 - g) + f2 * g
        return f1_, f2_

# -------- 3) Spectral-Prior Gate (ΔExG 引导) --------
# 用 ΔExG（或其他指数）生成软门，强调“更可能发生农田变化的区域”
class SpectralPriorGate(nn.Module):
    def __init__(self, in_ch, alpha=0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(1, in_ch, 1, bias=False),
            nn.Sigmoid()
        )
        self.alpha = alpha

    def forward(self, feat, delta_exg):
        # delta_exg: [B,1,H,W] -> 投影到通道数 in_ch
        m = self.proj(delta_exg)
        return feat * (1 + self.alpha * m)
