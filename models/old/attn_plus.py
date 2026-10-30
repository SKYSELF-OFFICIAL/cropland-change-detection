# models/attn_plus.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------- 一些小工具 ---------
def depthwise_conv(in_ch, k, dilation=1, bias=False):
    return nn.Conv2d(in_ch, in_ch, kernel_size=k, padding=(k//2)*dilation,
                     dilation=dilation, groups=in_ch, bias=bias)

def pointwise_conv(in_ch, out_ch, bias=False):
    return nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=bias)

def compute_delta_exg(x6):
    # x6: [B,6,H,W] -> (R1,G1,B1,R2,G2,B2)
    R1, G1, B1 = x6[:,0:1], x6[:,1:2], x6[:,2:3]
    R2, G2, B2 = x6[:,3:4], x6[:,4:5], x6[:,5:6]
    exg1 = 2*G1 - R1 - B1
    exg2 = 2*G2 - R2 - B2
    return exg2 - exg1  # [B,1,H,W]

# --------- (A) 频域/边缘先验门（轻量版）---------
class HighFreqGate(nn.Module):
    """
    用 Sobel + Laplacian 近似高频先验，生成软门提升边界与纹理。
    """
    def __init__(self, in_ch, alpha=0.25):
        super().__init__()
        # 用固定核做 Sobel / Laplacian
        sobel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=torch.float32).view(1,1,3,3)
        sobel_y = torch.tensor([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=torch.float32).view(1,1,3,3)
        lap     = torch.tensor([[0,1,0],[1,-4,1],[0,1,0]], dtype=torch.float32).view(1,1,3,3)
        self.register_buffer("kx", sobel_x)
        self.register_buffer("ky", sobel_y)
        self.register_buffer("kl", lap)
        self.alpha = alpha
        self.proj = nn.Sequential(
            pointwise_conv(1, in_ch, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):  # x: [B,C,H,W], 输入用其均值做高频
        g = x.mean(1, keepdim=True)
        gx = F.conv2d(g, self.kx, padding=1)
        gy = F.conv2d(g, self.ky, padding=1)
        gl = F.conv2d(g, self.kl, padding=1)
        hf = (gx.abs() + gy.abs() + gl.abs())
        m = self.proj(hf)  # [B,C,H,W]
        return x * (1 + self.alpha * m)

# --------- (B) 大核空间注意（LKA 样式）---------
class LargeKernelSpatialAttention(nn.Module):
    """
    参考 LKA/SegNeXt 思路：DW(5x5) -> DW(dilated 7x7, d=3) -> PW
    """
    def __init__(self, in_ch):
        super().__init__()
        self.dw1 = depthwise_conv(in_ch, k=5)
        self.dw2 = depthwise_conv(in_ch, k=7, dilation=3)
        self.pw  = pointwise_conv(in_ch, in_ch)
        self.out = nn.Sigmoid()

    def forward(self, x):
        u = self.dw2(self.dw1(x))
        u = self.pw(u)
        a = self.out(u)
        return x * a

# --------- (C) 多尺度空间聚合注意（Pyramid）---------
class PyramidSpatialPool(nn.Module):
    """
    SPP 风格地做多尺度上下文（1/2/4）后聚合出一个空间权重。
    """
    def __init__(self, in_ch, pools=(1,2,4)):
        super().__init__()
        self.pools = pools
        self.fuse = nn.Sequential(
            pointwise_conv(in_ch * (len(pools)+1), in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            pointwise_conv(in_ch, in_ch, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        feats = [x]
        H, W = x.size(2), x.size(3)
        for p in self.pools:
            y = F.adaptive_avg_pool2d(x, output_size=(H//p, W//p))
            y = F.interpolate(y, size=(H,W), mode="bilinear", align_corners=True)
            feats.append(y)
        w = self.fuse(torch.cat(feats, dim=1))
        return x * w

# --------- (D) 变化感知空间注意（核心 CSA 单元）---------
class ChangeAwareSpatialAttention(nn.Module):
    """
    把 |f2-f1|（结构变化）+ ΔExG（光谱/农田先验）+ 大核空间注意 + 多尺度池化 + 高频门缝合。
    输出是一个对 “变化区域” 友好的空间注意特征。
    """
    def __init__(self, in_ch, use_hf=True):
        super().__init__()
        self.use_hf = use_hf
        # 将 (|diff|, delta_exg) 投影到 in_ch 做引导
        self.guide = nn.Sequential(
            pointwise_conv(2, in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True)
        )
        self.lka  = LargeKernelSpatialAttention(in_ch)
        self.psp  = PyramidSpatialPool(in_ch)
        self.hfg  = HighFreqGate(in_ch) if use_hf else nn.Identity()

        # 最后融合： residual + gate
        self.fuse = nn.Sequential(
            pointwise_conv(in_ch*2, in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, f1, f2, delta_exg):
        # 构造引导
        diff = torch.abs(f2 - f1)        # [B,C,H,W] -> 先压成单通道能更稳，这里用均值
        d1   = diff.mean(1, keepdim=True)
        g    = torch.cat([d1, delta_exg], dim=1)  # [B,2,H,W]
        g    = self.guide(g)                       # [B,C,H,W]

        # 引导到特征上
        z = f2 + g
        z = self.lka(z)
        z = self.psp(z)
        z = self.hfg(z)

        out = self.fuse(torch.cat([f2, z], dim=1))
        return out  # [B,C,H,W]

# --------- (E) 一个小的跨时相门（可选）---------
class CTGate(nn.Module):
    """ 轻量 cross-temporal gate：基于 [f1, f2, |diff|] 产生融合门 """
    def __init__(self, in_ch):
        super().__init__()
        self.gate = nn.Sequential(
            pointwise_conv(in_ch*3, in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            pointwise_conv(in_ch, in_ch, bias=False),
            nn.Sigmoid()
        )
    def forward(self, f1, f2):
        g = self.gate(torch.cat([f1, f2, torch.abs(f2-f1)], dim=1))
        return f2 * g + f1 * (1 - g)

