from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


def _build_resnet(backbone: str = "resnet34", pretrained: bool = True):
    backbone = backbone.lower()
    if backbone == "resnet34":
        weights = tv_models.ResNet34_Weights.DEFAULT if pretrained else None
        return tv_models.resnet34(weights=weights), [64, 128, 256, 512]
    elif backbone == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        return tv_models.resnet18(weights=weights), [64, 128, 256, 512]
    else:
        raise ValueError(f"Unsupported backbone '{backbone}'. Use 'resnet34' or 'resnet18'.")


def adapt_conv1(conv1: nn.Conv2d, in_channels: int) -> nn.Conv2d:
    """Adapt pretrained 3-channel conv1 to 1-channel (Thermal) or 4-channel (RGBT)."""
    if in_channels == 3:
        return conv1
    new_conv = nn.Conv2d(
        in_channels,
        conv1.out_channels,
        kernel_size=conv1.kernel_size,
        stride=conv1.stride,
        padding=conv1.padding,
        bias=(conv1.bias is not None),
    )
    with torch.no_grad():
        w = conv1.weight.data  # [64, 3, 7, 7]
        if in_channels == 1:
            new_conv.weight.data.copy_(w.mean(dim=1, keepdim=True))
        elif in_channels == 4:
            new_conv.weight.data[:, :3].copy_(w)
            new_conv.weight.data[:, 3:4].copy_(w.mean(dim=1, keepdim=True))
        else:
            mean_w = w.mean(dim=1, keepdim=True)
            new_conv.weight.data.copy_(mean_w.repeat(1, in_channels, 1, 1))
    return new_conv


class ResNetEncoder(nn.Module):
    """Multi-scale ResNet feature extractor returning strides [4, 8, 16, 32]."""

    def __init__(self, in_channels: int = 3, backbone: str = "resnet34", pretrained: bool = True):
        super().__init__()
        net, self.channels = _build_resnet(backbone=backbone, pretrained=pretrained)
        self.conv1 = adapt_conv1(net.conv1, in_channels)
        self.bn1 = net.bn1
        self.relu = net.relu
        self.maxpool = net.maxpool
        self.layer1 = net.layer1  # stride 4,  64
        self.layer2 = net.layer2  # stride 8,  128
        self.layer3 = net.layer3  # stride 16, 256
        self.layer4 = net.layer4  # stride 32, 512

    def forward_stem(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        return x

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.forward_stem(x)
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)
        return [c1, c2, c3, c4]


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1, dilation: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FPNDecoder(nn.Module):
    """Unified lightweight multi-scale FPN decoder shared across all ResNet-34 models."""

    def __init__(self, in_channels: List[int], fpn_dim: int = 128, num_classes: int = 9, dropout: float = 0.1):
        super().__init__()
        self.lat4 = nn.Conv2d(in_channels[3], fpn_dim, kernel_size=1, bias=False)
        self.lat3 = nn.Conv2d(in_channels[2], fpn_dim, kernel_size=1, bias=False)
        self.lat2 = nn.Conv2d(in_channels[1], fpn_dim, kernel_size=1, bias=False)
        self.lat1 = nn.Conv2d(in_channels[0], fpn_dim, kernel_size=1, bias=False)

        self.smooth4 = ConvBNReLU(fpn_dim, fpn_dim)
        self.smooth3 = ConvBNReLU(fpn_dim, fpn_dim)
        self.smooth2 = ConvBNReLU(fpn_dim, fpn_dim)
        self.smooth1 = ConvBNReLU(fpn_dim, fpn_dim)

        self.fuse = nn.Sequential(
            ConvBNReLU(fpn_dim * 4, fpn_dim),
            nn.Dropout2d(dropout),
            nn.Conv2d(fpn_dim, num_classes, kernel_size=1),
        )

    def forward(self, feats: List[torch.Tensor], target_size: Tuple[int, int]) -> torch.Tensor:
        c1, c2, c3, c4 = feats
        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[2:], mode="bilinear", align_corners=False)
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[2:], mode="bilinear", align_corners=False)
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[2:], mode="bilinear", align_corners=False)

        p4 = self.smooth4(p4)
        p3 = self.smooth3(p3)
        p2 = self.smooth2(p2)
        p1 = self.smooth1(p1)

        s1_size = c1.shape[2:]
        cat = torch.cat(
            [
                p1,
                F.interpolate(p2, size=s1_size, mode="bilinear", align_corners=False),
                F.interpolate(p3, size=s1_size, mode="bilinear", align_corners=False),
                F.interpolate(p4, size=s1_size, mode="bilinear", align_corners=False),
            ],
            dim=1,
        )
        logits = self.fuse(cat)
        return F.interpolate(logits, size=target_size, mode="bilinear", align_corners=False)


class AuxSegHead(nn.Module):
    """Lightweight auxiliary segmentation head for deep supervision of individual branches."""

    def __init__(self, in_ch: int, num_classes: int = 9):
        super().__init__()
        self.head = nn.Sequential(
            ConvBNReLU(in_ch, 128, kernel_size=3, padding=1),
            nn.Conv2d(128, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        return F.interpolate(self.head(x), size=target_size, mode="bilinear", align_corners=False)


class MultiModalSegLoss(nn.Module):
    """Cross-Entropy + Multi-Class Soft Dice Loss + optional auxiliary deep supervision."""

    def __init__(self, num_classes: int = 9, dice_weight: float = 0.5, aux_weight: float = 0.2):
        super().__init__()
        self.num_classes = num_classes
        self.dice_weight = dice_weight
        self.aux_weight = aux_weight
        self.ce = nn.CrossEntropyLoss()

    def _dice_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        # Focus Dice across all classes present in batch for stable small-object optimization
        dims = (0, 2, 3)
        inter = torch.sum(probs * one_hot, dim=dims)
        denom = torch.sum(probs + one_hot, dim=dims)
        valid = torch.sum(one_hot, dim=dims) > 0
        dice = (2.0 * inter + 1.0) / (denom + 1.0)
        if valid.any():
            return 1.0 - dice[valid].mean()
        return 1.0 - dice.mean()

    def _single_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss = self.ce(logits, targets)
        if self.dice_weight > 0:
            loss = loss + self.dice_weight * self._dice_loss(logits, targets)
        return loss

    def forward(self, outputs: Dict[str, torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
        total = self._single_loss(outputs["logits"], targets)
        if self.aux_weight > 0:
            aux_losses = []
            for key in ("aux_rgb", "aux_th"):
                if key in outputs and outputs[key] is not None:
                    aux_losses.append(self._single_loss(outputs[key], targets))
            if aux_losses:
                total = total + self.aux_weight * (sum(aux_losses) / len(aux_losses))
        return total
