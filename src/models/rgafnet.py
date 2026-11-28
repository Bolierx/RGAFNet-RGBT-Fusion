"""
RGAFNet: Reliability-Gated and Alignment-Aware Fusion Network (Core Proposed Method).

Key Components (each individually ablatable):
  1. AAM (Alignment-Aware Multi-Scale Context Module):
     Multi-dilation depthwise-separable contextual aggregation before cross-modal fusion,
     expanding local spatial correspondence tolerance to mitigate sensor desynchronization / shift.
  2. RGM (Reliability-Gated Spatial-Channel Fusion Module):
     Explicitly predicts per-pixel modality reliability weights (W_rgb, W_th) using local
     feature statistics (mean, max, energy/std) and global channel descriptors, dynamically
     down-weighting dark/noisy/occluded/missing modalities while exposing interpretable weight maps.
  3. Modality Dropout & Auxiliary Deep Supervision:
     Applied during training to guarantee graceful degradation under complete sensor outage.
"""
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ResNetEncoder, FPNDecoder, AuxSegHead, ConvBNReLU


class AlignmentAwareModule(nn.Module):
    """
    Multi-scale depthwise-separable dilated context aggregation (d=1, 2, 4)
    to enlarge spatial correspondence tolerance under RGB-T temporal desynchronization.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.dw1 = nn.Conv2d(channels, channels, 3, padding=1, dilation=1, groups=channels, bias=False)
        self.dw2 = nn.Conv2d(channels, channels, 3, padding=2, dilation=2, groups=channels, bias=False)
        self.dw4 = nn.Conv2d(channels, channels, 3, padding=4, dilation=4, groups=channels, bias=False)
        self.proj = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        # Learnable cross-modal offset gate conditioned on feature difference
        self.align_gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels // 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, channels, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, ref_feat: torch.Tensor, target_feat: torch.Tensor) -> torch.Tensor:
        ctx = self.proj(torch.cat([self.dw1(target_feat), self.dw2(target_feat), self.dw4(target_feat)], dim=1))
        gate = self.align_gate(torch.cat([ref_feat, ctx], dim=1))
        return target_feat + gate * ctx


class ReliabilityGatedFusion(nn.Module):
    """
    Reliability-Gated Spatial-Channel Fusion (RGM).
    Computes interpretable per-pixel reliability weights (w_rgb, w_th) summing to 1,
    followed by cross-modal channel recalibration.
    """

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(16, channels // reduction)

        # Modality-specific spatial reliability scorer using [mean, max, L2-energy] + bottleneck feature
        self.rgb_quality = nn.Sequential(
            nn.Conv2d(channels + 3, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )
        self.th_quality = nn.Sequential(
            nn.Conv2d(channels + 3, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )

        # Channel reliability recalibration conditioned on both modalities
        self.channel_gate = nn.Sequential(
            nn.Linear(channels * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels * 2),
            nn.Sigmoid(),
        )

        self.out_conv = ConvBNReLU(channels, channels, kernel_size=3, padding=1)

    @staticmethod
    def _spatial_stats(x: torch.Tensor) -> torch.Tensor:
        mean_map = x.mean(dim=1, keepdim=True)
        max_map = x.max(dim=1, keepdim=True).values
        energy_map = torch.sqrt(torch.mean(x * x, dim=1, keepdim=True) + 1e-6)
        return torch.cat([mean_map, max_map, energy_map], dim=1)

    def forward(
        self, f_rgb: torch.Tensor, f_th: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 1. Per-pixel spatial reliability estimation
        q_rgb = self.rgb_quality(torch.cat([f_rgb, self._spatial_stats(f_rgb)], dim=1))
        q_th = self.th_quality(torch.cat([f_th, self._spatial_stats(f_th)], dim=1))

        # Suppress modality score explicitly if input feature energy is near-zero (complete sensor outage)
        rgb_active = (f_rgb.abs().mean(dim=(1, 2, 3), keepdim=True) > 1e-5).float()
        th_active = (f_th.abs().mean(dim=(1, 2, 3), keepdim=True) > 1e-5).float()
        q_rgb = q_rgb * rgb_active + (-10.0) * (1.0 - rgb_active)
        q_th = q_th * th_active + (-10.0) * (1.0 - th_active)

        weights = F.softmax(torch.cat([q_rgb, q_th], dim=1), dim=1)  # [B, 2, H, W]
        w_rgb = weights[:, 0:1]
        w_th = weights[:, 1:2]

        # 2. Global channel-wise cross-modal calibration
        g_rgb = F.adaptive_avg_pool2d(f_rgb, 1).flatten(1)
        g_th = F.adaptive_avg_pool2d(f_th, 1).flatten(1)
        ch_w = self.channel_gate(torch.cat([g_rgb, g_th], dim=1))
        c = f_rgb.shape[1]
        ch_rgb = ch_w[:, :c].unsqueeze(-1).unsqueeze(-1)
        ch_th = ch_w[:, c:].unsqueeze(-1).unsqueeze(-1)

        # 3. Reliability-weighted fusion
        fused = (w_rgb * (f_rgb * (0.5 + ch_rgb))) + (w_th * (f_th * (0.5 + ch_th)))
        fused = self.out_conv(fused)
        return fused, w_rgb, w_th


class SimpleConcatFusion(nn.Module):
    """Ablation fallback when RGM is disabled: standard Concat + 1x1 Conv."""

    def __init__(self, channels: int):
        super().__init__()
        self.proj = ConvBNReLU(channels * 2, channels, kernel_size=1, padding=0)

    def forward(
        self, f_rgb: torch.Tensor, f_th: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        fused = self.proj(torch.cat([f_rgb, f_th], dim=1))
        b, _, h, w = f_rgb.shape
        half = torch.full((b, 1, h, w), 0.5, device=f_rgb.device, dtype=f_rgb.dtype)
        return fused, half, half


class RGAFBlock(nn.Module):
    """One scale of Reliability-Gated & Alignment-Aware Fusion."""

    def __init__(self, channels: int, use_rgm: bool = True, use_aam: bool = True):
        super().__init__()
        self.use_aam = use_aam
        self.use_rgm = use_rgm
        if use_aam:
            self.aam_th = AlignmentAwareModule(channels)
            self.aam_rgb = AlignmentAwareModule(channels)
        self.fusion = ReliabilityGatedFusion(channels) if use_rgm else SimpleConcatFusion(channels)

    def forward(
        self, f_rgb: torch.Tensor, f_th: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.use_aam:
            f_th_aligned = self.aam_th(f_rgb, f_th)
            f_rgb_aligned = self.aam_rgb(f_th, f_rgb)
        else:
            f_rgb_aligned, f_th_aligned = f_rgb, f_th
        return self.fusion(f_rgb_aligned, f_th_aligned)


class RGAFNet(nn.Module):
    """
    Reliability-Gated and Alignment-Aware Fusion Network (RGAFNet).
    Supports ablation flags (`use_rgm`, `use_aam`), training-time Modality Dropout,
    and returning spatial reliability weight maps (`return_gates=True`) for visualization.
    """

    def __init__(
        self,
        num_classes: int = 9,
        pretrained: bool = True,
        backbone: str = "resnet34",
        use_rgm: bool = True,
        use_aam: bool = True,
    ):
        super().__init__()
        self.use_rgm = use_rgm
        self.use_aam = use_aam

        self.rgb_encoder = ResNetEncoder(in_channels=3, backbone=backbone, pretrained=pretrained)
        self.th_encoder = ResNetEncoder(in_channels=1, backbone=backbone, pretrained=pretrained)
        channels = self.rgb_encoder.channels  # [64, 128, 256, 512]

        self.fusion_blocks = nn.ModuleList(
            [RGAFBlock(ch, use_rgm=use_rgm, use_aam=use_aam) for ch in channels]
        )
        self.decoder = FPNDecoder(channels, fpn_dim=128, num_classes=num_classes)

        # Auxiliary heads for deep supervision (training only)
        self.aux_rgb_head = AuxSegHead(channels[2], num_classes=num_classes)
        self.aux_th_head = AuxSegHead(channels[2], num_classes=num_classes)

    @staticmethod
    def _apply_modality_dropout(
        rgb: torch.Tensor, thermal: torch.Tensor, mod_drop_prob: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Randomly zero out ONE modality per sample (never both simultaneously)."""
        if mod_drop_prob <= 0.0:
            return rgb, thermal
        b = rgb.shape[0]
        device = rgb.device
        rand_vals = torch.rand(b, device=device)
        drop_rgb = (rand_vals < mod_drop_prob).view(b, 1, 1, 1)
        drop_th = ((rand_vals >= mod_drop_prob) & (rand_vals < 2.0 * mod_drop_prob)).view(b, 1, 1, 1)
        rgb_out = rgb.masked_fill(drop_rgb, 0.0)
        th_out = thermal.masked_fill(drop_th, 0.0)
        return rgb_out, th_out

    def forward(
        self,
        rgb: torch.Tensor,
        thermal: torch.Tensor,
        mod_drop_prob: float = 0.0,
        return_gates: bool = False,
    ) -> Dict[str, torch.Tensor]:
        # Detect complete missing modality at input level so BN bias does not mask sensor outage
        rgb_valid = (rgb.abs().amax(dim=(1, 2, 3), keepdim=True) > 1e-6).to(rgb.dtype)
        th_valid = (thermal.abs().amax(dim=(1, 2, 3), keepdim=True) > 1e-6).to(thermal.dtype)

        rgb_feats = self.rgb_encoder(rgb)
        th_feats = self.th_encoder(thermal)

        # Feature-level modality dropout during training keeps encoder BN & aux supervision clean
        # while training the fusion/decoder layers identically to input-level sensor outage.
        if self.training and mod_drop_prob > 0.0:
            b = rgb.shape[0]
            rand_vals = torch.rand(b, device=rgb.device)
            drop_rgb = (rand_vals < mod_drop_prob).view(b, 1, 1, 1)
            drop_th = ((rand_vals >= mod_drop_prob) & (rand_vals < 2.0 * mod_drop_prob)).view(b, 1, 1, 1)
            rgb_valid = rgb_valid.masked_fill(drop_rgb, 0.0)
            th_valid = th_valid.masked_fill(drop_th, 0.0)

        fused_feats: List[torch.Tensor] = []
        gates_rgb: List[torch.Tensor] = []
        gates_th: List[torch.Tensor] = []

        for f_r, f_t, block in zip(rgb_feats, th_feats, self.fusion_blocks):
            f_r = f_r * rgb_valid
            f_t = f_t * th_valid
            fused, w_r, w_t = block(f_r, f_t)
            fused_feats.append(fused)
            if return_gates:
                gates_rgb.append(w_r)
                gates_th.append(w_t)

        size = rgb.shape[2:]
        logits = self.decoder(fused_feats, target_size=size)
        out: Dict[str, torch.Tensor] = {"logits": logits}

        if self.training:
            # Only supervise active branches when un-dropped
            out["aux_rgb"] = self.aux_rgb_head(rgb_feats[2], target_size=size)
            out["aux_th"] = self.aux_th_head(th_feats[2], target_size=size)

        if return_gates:
            # Upsample average multi-scale reliability map to input size for interpretable visualization
            avg_w_rgb = sum(
                F.interpolate(w, size=size, mode="bilinear", align_corners=False) for w in gates_rgb
            ) / len(gates_rgb)
            avg_w_th = sum(
                F.interpolate(w, size=size, mode="bilinear", align_corners=False) for w in gates_th
            ) / len(gates_th)
            out["w_rgb"] = avg_w_rgb
            out["w_th"] = avg_w_th

        return out
