# models/unet_spa.py
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------- 基础模块 ----------------
class DoubleConv(nn.Module):
    """Conv -> BN -> ReLU -> Conv -> BN -> ReLU"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)


class Down(nn.Module):
    """MaxPool2d + DoubleConv"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch)
        )
    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    """
    上采样（ConvTranspose2d）后与 skip concat，再 DoubleConv
    in_ch 需等于 (上采样后特征通道 + skip通道)
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        # 反卷积使通道减半（匹配标准UNet）
        self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        # x: decoder 当前特征（通道= in_ch//2）
        # skip: 上一级的跳连特征（通道= in_ch//2）
        x = self.up(x)
        # 尺寸对齐
        if x.size()[2:] != skip.size()[2:]:
            x = F.pad(
                x,
                [ (skip.size(3)-x.size(3)) // 2, (skip.size(3)-x.size(3)) - (skip.size(3)-x.size(3)) // 2,
                  (skip.size(2)-x.size(2)) // 2, (skip.size(2)-x.size(2)) - (skip.size(2)-x.size(2)) // 2 ]
            )
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)
    def forward(self, x):
        return self.conv(x)


# ---------------- SPA 模块（跨层融合稳健版） ----------------
class SPA(nn.Module):
    """
    融合 (低层, 高层) 特征：
      1) 将高层特征双线性上采样到低层分辨率
      2) 用 1x1 conv 将高层通道对齐到低层通道数
      3) 以 [低层, 对齐后的高层] 为输入，预测注意力图 A \in [0,1]
      4) 输出： A * 低层 + (1-A) * 高层_aligned   （通道与低层一致）
    """
    def __init__(self, c_low: int, c_high: int):
        super().__init__()
        self.align_high = nn.Conv2d(c_high, c_low, kernel_size=1, bias=False)
        self.attn = nn.Conv2d(2 * c_low, 1, kernel_size=1, bias=True)

    def forward(self, f_low, f_high):
        # 对齐空间分辨率到 f_low
        if f_high.size()[2:] != f_low.size()[2:]:
            f_high = F.interpolate(f_high, size=f_low.size()[2:], mode='bilinear', align_corners=False)
        # 通道对齐
        f_high_aligned = self.align_high(f_high)  # [B, c_low, H, W]
        # 注意力
        a = torch.sigmoid(self.attn(torch.cat([f_low, f_high_aligned], dim=1)))  # [B,1,H,W]
        # 融合（输出通道 = c_low）
        out = a * f_low + (1.0 - a) * f_high_aligned
        return out


# ---------------- UNet + SPA ----------------
class UNet_SPA(nn.Module):
    """
    单流 UNet（输入6通道：RGB_t1+RGB_t2），
    在编码器相邻层间用 SPA 做跨层引导融合，
    解码器为标准 UNet 结构。
    输出 logits（未 sigmoid），便于使用 BCEWithLogits/Dice 混合损失。
    """
    def __init__(self, in_channels=6, out_channels=1, base_ch=64):
        super().__init__()
        assert in_channels == 6, "UNet_SPA 设计为6通道输入（t1 RGB + t2 RGB）"

        c1, c2, c3, c4, c5 = base_ch, base_ch*2, base_ch*4, base_ch*8, base_ch*8

        # Encoder
        self.inc   = DoubleConv(in_channels, c1)  # -> 64
        self.down1 = Down(c1, c2)                 # -> 128
        self.down2 = Down(c2, c3)                 # -> 256
        self.down3 = Down(c3, c4)                 # -> 512
        self.down4 = Down(c4, c5)                 # -> 512 (bottleneck)

        # SPA: (低层, 高层)
        self.spa1 = SPA(c_low=c1, c_high=c2)      # fuse(f1, f2)
        self.spa2 = SPA(c_low=c2, c_high=c3)      # fuse(f2, f3)
        self.spa3 = SPA(c_low=c3, c_high=c4)      # fuse(f3, f4)
        self.spa4 = SPA(c_low=c4, c_high=c5)      # fuse(f4, f5)

        # Decoder（标准UNet对应通道）
        self.up1 = Up(in_ch=c4 + c4, out_ch=c3)   # (上采样后通道=c4, skip=c4) -> out c3
        self.up2 = Up(in_ch=c3 + c3, out_ch=c2)   # -> c2
        self.up3 = Up(in_ch=c2 + c2, out_ch=c1)   # -> c1
        self.up4 = Up(in_ch=c1 + c1, out_ch=c1)   # -> c1
        self.outc = OutConv(c1, out_channels)

    def forward(self, x):
        # 编码
        f1 = self.inc(x)     # [B, c1, H,   W]
        f2 = self.down1(f1)  # [B, c2, H/2, W/2]
        f3 = self.down2(f2)  # [B, c3, H/4, W/4]
        f4 = self.down3(f3)  # [B, c4, H/8, W/8]
        f5 = self.down4(f4)  # [B, c5, H/16,W/16]

        # 跨层 SPA 融合，得到 skip 特征（通道与低层一致）
        s1 = self.spa1(f1, f2)  # [B, c1, H,   W]
        s2 = self.spa2(f2, f3)  # [B, c2, H/2, W/2]
        s3 = self.spa3(f3, f4)  # [B, c3, H/4, W/4]
        s4 = self.spa4(f4, f5)  # [B, c4, H/8, W/8]

        # 解码（注意 Up 的 in_ch 设计假定：concat 前的 x 与 skip 通道相等）
        x = self.up1(f5, s4)    # in_ch = c4(up) + c4(skip)
        x = self.up2(x, s3)     # in_ch = c3 + c3
        x = self.up3(x, s2)     # in_ch = c2 + c2
        x = self.up4(x, s1)     # in_ch = c1 + c1
        logits = self.outc(x)   # 未 sigmoid
        return logits


if __name__ == "__main__":
    # 快速自测
    m = UNet_SPA(in_channels=6, out_channels=1, base_ch=64)
    X = torch.randn(2, 6, 256, 256)
    Y = m(X)
    print("out:", Y.shape)  # 应为 [2,1,256,256]

