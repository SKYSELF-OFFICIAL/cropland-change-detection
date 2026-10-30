import torch
import torch.nn as nn
from .simple_unet import UNet
from .unet_pr import compute_exg

class UNet_BA_PR(UNet):
    def __init__(self, in_channels=6, out_channels=1, bilinear=True):
        # 输入多 1 通道 (ΔExG)
        super(UNet_BA_PR, self).__init__(in_channels+1, out_channels, bilinear)

        # 边界分支
        self.edge_head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1)
        )

    def forward(self, x):
        # 拼接 ΔExG
        delta_exg = compute_exg(x)
        x_new = torch.cat([x, delta_exg], dim=1)

        # 编码器 + 解码器流程
        x1 = self.inc(x_new)   # 64
        x2 = self.down1(x1)    # 128
        x3 = self.down2(x2)    # 256
        x4 = self.down3(x3)    # 512
        x5 = self.down4(x4)    # 1024

        x = self.up1(x5, x4)   # 512
        x = self.up2(x, x3)    # 256
        x = self.up3(x, x2)    # 128
        x = self.up4(x, x1)    # 64

        logits = self.outc(x)
        edge_logits = self.edge_head(x)

        return torch.sigmoid(logits), torch.sigmoid(edge_logits)
