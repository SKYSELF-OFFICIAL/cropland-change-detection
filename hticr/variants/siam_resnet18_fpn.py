import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class SiameseResNet18FPN(nn.Module):
    """
    A0: Strong 2D Siamese baseline.

    Input:
        x: [B, 6, H, W]
           x[:, 0:3] is T1 RGB, x[:, 3:6] is T2 RGB.

    Output:
        logits: [B, out_channels, H, W]

    Structure:
        Shared ImageNet-pretrained ResNet18
        -> multi-scale symmetric absolute differences
        -> lightweight FPN decoder
        -> change logits
    """

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 1,
        fpn_channels: int = 128,
        pretrained: bool = True,
        normalize_input: bool = True,
    ):
        super().__init__()

        if in_channels != 6:
            raise ValueError(
                f"SiameseResNet18FPN expects in_channels=6, got {in_channels}."
            )
        if out_channels < 1:
            raise ValueError("out_channels must be >= 1.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.normalize_input = normalize_input

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)

        # Shared Siamese encoder. The classification head is intentionally discarded.
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1  # 1/4, 64 channels
        self.layer2 = backbone.layer2  # 1/8, 128 channels
        self.layer3 = backbone.layer3  # 1/16, 256 channels
        self.layer4 = backbone.layer4  # 1/32, 512 channels

        # ImageNet normalization. Dataset images should be float tensors in [0, 1].
        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )

        # Lateral projections for the four symmetric difference maps.
        self.lateral1 = nn.Conv2d(64, fpn_channels, kernel_size=1, bias=False)
        self.lateral2 = nn.Conv2d(128, fpn_channels, kernel_size=1, bias=False)
        self.lateral3 = nn.Conv2d(256, fpn_channels, kernel_size=1, bias=False)
        self.lateral4 = nn.Conv2d(512, fpn_channels, kernel_size=1, bias=False)

        # FPN smoothing layers.
        self.smooth1 = ConvBNReLU(fpn_channels, fpn_channels)
        self.smooth2 = ConvBNReLU(fpn_channels, fpn_channels)
        self.smooth3 = ConvBNReLU(fpn_channels, fpn_channels)
        self.smooth4 = ConvBNReLU(fpn_channels, fpn_channels)

        # Fuse all pyramid levels at 1/4 resolution.
        self.fuse = nn.Sequential(
            ConvBNReLU(fpn_channels * 4, fpn_channels),
            nn.Dropout2d(p=0.1),
            ConvBNReLU(fpn_channels, 64),
        )
        self.classifier = nn.Conv2d(64, out_channels, kernel_size=1)

        # Initialize only newly added decoder layers.
        self._init_decoder_weights()

    def _init_decoder_weights(self) -> None:
        modules = [
            self.lateral1,
            self.lateral2,
            self.lateral3,
            self.lateral4,
            self.smooth1,
            self.smooth2,
            self.smooth3,
            self.smooth4,
            self.fuse,
            self.classifier,
        ]
        for module in modules:
            for layer in module.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.kaiming_normal_(
                        layer.weight, mode="fan_out", nonlinearity="relu"
                    )
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
                elif isinstance(layer, nn.BatchNorm2d):
                    nn.init.ones_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        if not self.normalize_input:
            return x
        return (x - self.imagenet_mean) / self.imagenet_std

    def encode(self, x: torch.Tensor):
        x = self._normalize(x)
        x = self.stem(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return f1, f2, f3, f4

    @staticmethod
    def _upsample_like(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            x,
            size=ref.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 6:
            raise ValueError(
                "Expected input shape [B, 6, H, W], "
                f"but received {tuple(x.shape)}."
            )

        input_size = x.shape[-2:]
        t1 = x[:, :3]
        t2 = x[:, 3:6]

        t1_features = self.encode(t1)
        t2_features = self.encode(t2)

        # Symmetric multi-scale differences.
        d1, d2, d3, d4 = [
            torch.abs(a - b) for a, b in zip(t1_features, t2_features)
        ]

        # Top-down FPN.
        p4 = self.smooth4(self.lateral4(d4))
        p3 = self.smooth3(self.lateral3(d3) + self._upsample_like(p4, d3))
        p2 = self.smooth2(self.lateral2(d2) + self._upsample_like(p3, d2))
        p1 = self.smooth1(self.lateral1(d1) + self._upsample_like(p2, d1))

        target_size = p1.shape[-2:]
        fused = torch.cat(
            [
                p1,
                F.interpolate(p2, target_size, mode="bilinear", align_corners=False),
                F.interpolate(p3, target_size, mode="bilinear", align_corners=False),
                F.interpolate(p4, target_size, mode="bilinear", align_corners=False),
            ],
            dim=1,
        )

        logits = self.classifier(self.fuse(fused))
        logits = F.interpolate(
            logits,
            size=input_size,
            mode="bilinear",
            align_corners=False,
        )
        return logits


if __name__ == "__main__":
    model = SiameseResNet18FPN(
        in_channels=6,
        out_channels=1,
        pretrained=False,
        normalize_input=False,
    )
    sample = torch.randn(2, 6, 256, 256)
    output = model(sample)
    print("Output shape:", output.shape)