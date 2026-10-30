import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------
# 基础卷积块
# --------------------------
class DoubleConv(nn.Module):
    """(conv => BN => ReLU) * 2"""
    def __init__(self, in_ch, out_ch):
        super(DoubleConv, self).__init__()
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

# --------------------------
# 上采样 + 拼接
# --------------------------
class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(Up, self).__init__()
        self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size(2) - x1.size(2)
        diffX = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

# --------------------------
# 双时相注意力模块 CSA
# --------------------------
class CSA(nn.Module):
    def __init__(self, channels):
        super(CSA, self).__init__()
        self.query_conv = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.key_conv   = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, xA, xB):
        B, C, H, W = xA.size()
        proj_query = self.query_conv(xA).view(B, -1, H * W).permute(0, 2, 1)  # B,HW,C/8
        proj_key   = self.key_conv(xB).view(B, -1, H * W)                     # B,C/8,HW
        energy     = torch.bmm(proj_query, proj_key)                          # B,HW,HW
        attention  = F.softmax(energy, dim=-1)
        proj_value = self.value_conv(xB).view(B, -1, H * W)                   # B,C,HW
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))               # B,C,HW
        out = out.view(B, C, H, W)
        out = self.gamma * out + xA
        return out

# --------------------------
# UNet_CSA
# --------------------------
class UNet_CSA(nn.Module):
    def __init__(self, in_channels=6, out_channels=1):
        super(UNet_CSA, self).__init__()

        # 编码器
        self.inc = DoubleConv(in_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(512, 512))

        # CSA 模块（作用于瓶颈层）
        self.csa = CSA(512)

        # 解码器
        self.up1 = Up(512 + 512, 256)
        self.up2 = Up(256 + 256, 128)
        self.up3 = Up(128 + 128, 64)
        self.up4 = Up(64 + 64, 64)

        # 输出层
        self.outc = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        # 分成两时相
        xA, xB = torch.chunk(x, 2, dim=1)  # (B,3,H,W) + (B,3,H,W)

        # 编码
        x1 = self.inc(x)       # (B,64,H,W)
        x2 = self.down1(x1)    # (B,128,H/2,W/2)
        x3 = self.down2(x2)    # (B,256,H/4,W/4)
        x4 = self.down3(x3)    # (B,512,H/8,W/8)
        x5 = self.down4(x4)    # (B,512,H/16,W/16)

        # CSA 融合两时相特征
        x5 = self.csa(x5, x5)

        # 解码
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        logits = self.outc(x)
        return logits

# --------------------------
# 测试
# --------------------------
if __name__ == "__main__":
    model = UNet_CSA(in_channels=6, out_channels=1)
    x = torch.randn(2, 6, 256, 256)
    y = model(x)
    print("输出大小:", y.shape)

