"""
Baseline and published reference models for RGB-T Semantic Segmentation:
  1. RGBOnlyNet      - Single-sensor baseline (RGB)
  2. ThermalOnlyNet  - Single-sensor baseline (Thermal)
  3. EarlyFusionNet  - Data-level simple fusion (4-channel RGBT input concat)
  4. LateFusionNet   - Decision-level simple fusion (dual-branch logits averaging)
  5. MFNet           - Published baseline (Ha et al., IROS 2017, lightweight dual-stream)
  6. RTFNet          - Published baseline (Sun et al., IEEE RA-L 2019, feature-level add fusion)
"""
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ResNetEncoder, FPNDecoder, ConvBNReLU


class RGBOnlyNet(nn.Module):
    def __init__(self, num_classes: int = 9, pretrained: bool = True, backbone: str = "resnet34"):
        super().__init__()
        self.encoder = ResNetEncoder(in_channels=3, backbone=backbone, pretrained=pretrained)
        self.decoder = FPNDecoder(self.encoder.channels, fpn_dim=128, num_classes=num_classes)

    def forward(self, rgb: torch.Tensor, thermal: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        feats = self.encoder(rgb)
        logits = self.decoder(feats, target_size=rgb.shape[2:])
        return {"logits": logits}


class ThermalOnlyNet(nn.Module):
    def __init__(self, num_classes: int = 9, pretrained: bool = True, backbone: str = "resnet34"):
        super().__init__()
        self.encoder = ResNetEncoder(in_channels=1, backbone=backbone, pretrained=pretrained)
        self.decoder = FPNDecoder(self.encoder.channels, fpn_dim=128, num_classes=num_classes)

    def forward(self, rgb: torch.Tensor, thermal: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        feats = self.encoder(thermal)
        logits = self.decoder(feats, target_size=thermal.shape[2:])
        return {"logits": logits}


class EarlyFusionNet(nn.Module):
    """Data-level simple fusion: concatenate RGB + Thermal into a 4-channel input tensor."""

    def __init__(self, num_classes: int = 9, pretrained: bool = True, backbone: str = "resnet34"):
        super().__init__()
        self.encoder = ResNetEncoder(in_channels=4, backbone=backbone, pretrained=pretrained)
        self.decoder = FPNDecoder(self.encoder.channels, fpn_dim=128, num_classes=num_classes)

    def forward(self, rgb: torch.Tensor, thermal: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        x = torch.cat([rgb, thermal], dim=1)
        feats = self.encoder(x)
        logits = self.decoder(feats, target_size=rgb.shape[2:])
        return {"logits": logits}


class LateFusionNet(nn.Module):
    """Decision-level simple fusion: average logits from independent RGB and Thermal branches."""

    def __init__(self, num_classes: int = 9, pretrained: bool = True, backbone: str = "resnet34"):
        super().__init__()
        self.rgb_encoder = ResNetEncoder(in_channels=3, backbone=backbone, pretrained=pretrained)
        self.rgb_decoder = FPNDecoder(self.rgb_encoder.channels, fpn_dim=128, num_classes=num_classes)
        self.th_encoder = ResNetEncoder(in_channels=1, backbone=backbone, pretrained=pretrained)
        self.th_decoder = FPNDecoder(self.th_encoder.channels, fpn_dim=128, num_classes=num_classes)

    def forward(self, rgb: torch.Tensor, thermal: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        size = rgb.shape[2:]
        logits_rgb = self.rgb_decoder(self.rgb_encoder(rgb), target_size=size)
        logits_th = self.th_decoder(self.th_encoder(thermal), target_size=size)
        logits = 0.5 * (logits_rgb + logits_th)
        out = {"logits": logits}
        if self.training:
            out["aux_rgb"] = logits_rgb
            out["aux_th"] = logits_th
        return out


class RTFNet(nn.Module):
    """
    Re-implementation of RTFNet (Sun et al., IEEE RA-L 2019):
    Dual ResNet encoders with progressive element-wise addition from Thermal branch into RGB branch.
    """

    def __init__(self, num_classes: int = 9, pretrained: bool = True, backbone: str = "resnet34"):
        super().__init__()
        self.rgb_encoder = ResNetEncoder(in_channels=3, backbone=backbone, pretrained=pretrained)
        self.th_encoder = ResNetEncoder(in_channels=1, backbone=backbone, pretrained=pretrained)
        self.decoder = FPNDecoder(self.rgb_encoder.channels, fpn_dim=128, num_classes=num_classes)

    def forward(self, rgb: torch.Tensor, thermal: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        r = self.rgb_encoder.forward_stem(rgb)
        t = self.th_encoder.forward_stem(thermal)
        r = r + t

        r1 = self.rgb_encoder.layer1(r)
        t1 = self.th_encoder.layer1(t)
        r1 = r1 + t1

        r2 = self.rgb_encoder.layer2(r1)
        t2 = self.th_encoder.layer2(t1)
        r2 = r2 + t2

        r3 = self.rgb_encoder.layer3(r2)
        t3 = self.th_encoder.layer3(t2)
        r3 = r3 + t3

        r4 = self.rgb_encoder.layer4(r3)
        t4 = self.th_encoder.layer4(t3)
        r4 = r4 + t4

        logits = self.decoder([r1, r2, r3, r4], target_size=rgb.shape[2:])
        return {"logits": logits}


# ---------------- Published Lightweight Baseline: MFNet (Ha et al., IROS 2017) ----------------

class _MiniInception(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid = out_ch // 2
        self.conv_base = ConvBNReLU(in_ch, mid, kernel_size=3, padding=1)
        self.branch1 = ConvBNReLU(mid, mid, kernel_size=3, padding=1, dilation=1)
        self.branch2 = ConvBNReLU(mid, out_ch - mid, kernel_size=3, padding=2, dilation=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_base(x)
        return torch.cat([self.branch1(x), self.branch2(x)], dim=1)


class MFNet(nn.Module):
    """
    Lightweight dual-stream RGB-T architecture following Ha et al. (IROS 2017),
    providing a fast (~0.74M params) published reference point in accuracy-speed trade-off.
    """

    def __init__(self, num_classes: int = 9):
        super().__init__()
        rgb_ch = [16, 48, 48, 96, 96]
        th_ch = [16, 16, 16, 36, 36]

        # RGB encoder
        self.rgb_conv1 = ConvBNReLU(3, rgb_ch[0], kernel_size=3, padding=1)
        self.rgb_conv2_1 = ConvBNReLU(rgb_ch[0], rgb_ch[1])
        self.rgb_conv2_2 = ConvBNReLU(rgb_ch[1], rgb_ch[1])
        self.rgb_conv3_1 = ConvBNReLU(rgb_ch[1], rgb_ch[2])
        self.rgb_conv3_2 = ConvBNReLU(rgb_ch[2], rgb_ch[2])
        self.rgb_conv4 = _MiniInception(rgb_ch[2], rgb_ch[3])
        self.rgb_conv5 = _MiniInception(rgb_ch[3], rgb_ch[4])

        # Thermal encoder
        self.th_conv1 = ConvBNReLU(1, th_ch[0], kernel_size=3, padding=1)
        self.th_conv2_1 = ConvBNReLU(th_ch[0], th_ch[1])
        self.th_conv2_2 = ConvBNReLU(th_ch[1], th_ch[1])
        self.th_conv3_1 = ConvBNReLU(th_ch[1], th_ch[2])
        self.th_conv3_2 = ConvBNReLU(th_ch[2], th_ch[2])
        self.th_conv4 = _MiniInception(th_ch[2], th_ch[3])
        self.th_conv5 = _MiniInception(th_ch[3], th_ch[4])

        # Shared lightweight decoder with shortcut fusion
        self.dec4 = ConvBNReLU(rgb_ch[4] + th_ch[4], rgb_ch[3] + th_ch[3])
        self.dec3 = ConvBNReLU(rgb_ch[3] + th_ch[3], rgb_ch[2] + th_ch[2])
        self.dec2 = ConvBNReLU(rgb_ch[2] + th_ch[2], rgb_ch[1] + th_ch[1])
        self.dec1 = ConvBNReLU(rgb_ch[1] + th_ch[1], rgb_ch[0] + th_ch[0])
        self.head = nn.Conv2d(rgb_ch[0] + th_ch[0], num_classes, kernel_size=1)

    def forward(self, rgb: torch.Tensor, thermal: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        # Stage 1 (stride 2)
        r1 = F.max_pool2d(self.rgb_conv1(rgb), 2, 2)
        t1 = F.max_pool2d(self.th_conv1(thermal), 2, 2)
        # Stage 2 (stride 4)
        r2 = self.rgb_conv2_2(self.rgb_conv2_1(F.max_pool2d(r1, 2, 2)))
        t2 = self.th_conv2_2(self.th_conv2_1(F.max_pool2d(t1, 2, 2)))
        # Stage 3 (stride 8)
        r3 = self.rgb_conv3_2(self.rgb_conv3_1(F.max_pool2d(r2, 2, 2)))
        t3 = self.th_conv3_2(self.th_conv3_1(F.max_pool2d(t2, 2, 2)))
        # Stage 4 (stride 16)
        r4 = self.rgb_conv4(F.max_pool2d(r3, 2, 2))
        t4 = self.th_conv4(F.max_pool2d(t3, 2, 2))
        # Stage 5 (stride 32)
        r5 = self.rgb_conv5(F.max_pool2d(r4, 2, 2))
        t5 = self.th_conv5(F.max_pool2d(t4, 2, 2))

        x = torch.cat([r5, t5], dim=1)
        x = F.interpolate(x, size=r4.shape[2:], mode="bilinear", align_corners=False)
        x = self.dec4(x) + torch.cat([r4, t4], dim=1)

        x = F.interpolate(x, size=r3.shape[2:], mode="bilinear", align_corners=False)
        x = self.dec3(x) + torch.cat([r3, t3], dim=1)

        x = F.interpolate(x, size=r2.shape[2:], mode="bilinear", align_corners=False)
        x = self.dec2(x) + torch.cat([r2, t2], dim=1)

        x = F.interpolate(x, size=r1.shape[2:], mode="bilinear", align_corners=False)
        x = self.dec1(x) + torch.cat([r1, t1], dim=1)

        logits = F.interpolate(self.head(x), size=rgb.shape[2:], mode="bilinear", align_corners=False)
        return {"logits": logits}
