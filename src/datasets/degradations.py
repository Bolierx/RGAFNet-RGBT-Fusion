"""
Deterministic multi-sensor degradation simulation for quantitative robustness evaluation:
  1. Missing Modality (sensor dropout / outage)
  2. Sensor Noise (low-light RGB noise & thermal sensor noise)
  3. Temporal Desynchronization (modeled as spatial shift in moving-vehicle RGB-T imaging)
  4. Local Occlusion (mud/raindrop/physical block on one or both sensors)
"""
from typing import Dict, List, Tuple
import torch

DEGRADATION_GROUPS: Dict[str, List[str]] = {
    "missing_modality": ["rgb_missing", "thermal_missing"],
    "sensor_noise": [
        "rgb_lowlight_noise_low",
        "rgb_lowlight_noise_mid",
        "rgb_lowlight_noise_high",
        "thermal_noise_mid",
        "thermal_noise_high",
    ],
    "desync_shift": ["shift_4px", "shift_8px", "shift_12px", "shift_16px"],
    "occlusion": ["rgb_occ_10", "rgb_occ_25", "rgb_occ_40", "thermal_occ_25", "dual_occ_20"],
}

DEGRADATION_PRESETS: List[str] = ["clean"] + [
    d for group in DEGRADATION_GROUPS.values() for d in group
]

DEGRADATION_DISPLAY_NAMES: Dict[str, str] = {
    "clean": "Clean",
    "rgb_missing": "RGB Missing",
    "thermal_missing": "Thermal Missing",
    "rgb_lowlight_noise_low": "RGB LowLight+Noise (Low)",
    "rgb_lowlight_noise_mid": "RGB LowLight+Noise (Mid)",
    "rgb_lowlight_noise_high": "RGB LowLight+Noise (High)",
    "thermal_noise_mid": "Thermal Noise (Mid)",
    "thermal_noise_high": "Thermal Noise (High)",
    "shift_4px": "Desync Shift 4px",
    "shift_8px": "Desync Shift 8px",
    "shift_12px": "Desync Shift 12px",
    "shift_16px": "Desync Shift 16px",
    "rgb_occ_10": "RGB Occlusion 10%",
    "rgb_occ_25": "RGB Occlusion 25%",
    "rgb_occ_40": "RGB Occlusion 40%",
    "thermal_occ_25": "Thermal Occlusion 25%",
    "dual_occ_20": "Dual Non-Overlap Occ 20%",
}


def _shift_2d(x: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    """Shift [C, H, W] tensor by (dx, dy) pixels, padding exposed border with edge values."""
    c, h, w = x.shape
    out = x.clone()
    if dx > 0:
        out[:, :, dx:] = x[:, :, : w - dx]
        out[:, :, :dx] = x[:, :, :1].expand(c, h, dx)
    elif dx < 0:
        adx = -dx
        out[:, :, : w - adx] = x[:, :, adx:]
        out[:, :, w - adx :] = x[:, :, -1:].expand(c, h, adx)

    tmp = out.clone()
    if dy > 0:
        out[:, dy:, :] = tmp[:, : h - dy, :]
        out[:, :dy, :] = tmp[:, :1, :].expand(c, dy, w)
    elif dy < 0:
        ady = -dy
        out[:, : h - ady, :] = tmp[:, ady:, :]
        out[:, h - ady :, :] = tmp[:, -1:, :].expand(c, ady, w)
    return out


def _random_block_occlusion(
    x: torch.Tensor, area_ratio: float, gen: torch.Generator, region: str = "any"
) -> torch.Tensor:
    """Zero out a deterministic rectangular patch covering `area_ratio` of image area."""
    out = x.clone()
    _, h, w = out.shape
    side_scale = area_ratio ** 0.5
    occ_h = max(4, min(h - 1, int(round(h * side_scale))))
    occ_w = max(4, min(w - 1, int(round(w * side_scale))))

    if region == "left":
        x_max = max(1, (w // 2) - occ_w + 1)
        x0 = int(torch.randint(0, x_max, (1,), generator=gen).item())
    elif region == "right":
        x_min = min(w - occ_w, w // 2)
        x_span = max(1, (w - occ_w) - x_min + 1)
        x0 = x_min + int(torch.randint(0, x_span, (1,), generator=gen).item())
    else:
        x0 = int(torch.randint(0, max(1, w - occ_w + 1), (1,), generator=gen).item())

    y0 = int(torch.randint(0, max(1, h - occ_h + 1), (1,), generator=gen).item())
    out[:, y0 : y0 + occ_h, x0 : x0 + occ_w] = 0.0
    return out


def apply_degradation(
    rgb_01: torch.Tensor,
    th_01: torch.Tensor,
    degradation: str,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, bool, bool]:
    """
    Apply deterministic sensor degradation in [0, 1] pixel space.
    Returns: (rgb_deg, th_deg, rgb_is_missing, th_is_missing)
    """
    if degradation == "clean":
        return rgb_01, th_01, False, False

    gen = torch.Generator().manual_seed(seed)
    rgb = rgb_01.clone()
    th = th_01.clone()
    rgb_missing = False
    th_missing = False

    # 1. Missing Modality
    if degradation == "rgb_missing":
        rgb.zero_()
        rgb_missing = True
    elif degradation == "thermal_missing":
        th.zero_()
        th_missing = True

    # 2. Sensor Noise & Low-Light Attenuation
    elif degradation == "rgb_lowlight_noise_low":
        noise = torch.randn(rgb.shape, generator=gen, dtype=rgb.dtype) * 0.05
        rgb = torch.clamp(rgb * 0.45 + noise, 0.0, 1.0)
    elif degradation == "rgb_lowlight_noise_mid":
        noise = torch.randn(rgb.shape, generator=gen, dtype=rgb.dtype) * 0.10
        rgb = torch.clamp(rgb * 0.25 + noise, 0.0, 1.0)
    elif degradation == "rgb_lowlight_noise_high":
        noise = torch.randn(rgb.shape, generator=gen, dtype=rgb.dtype) * 0.18
        rgb = torch.clamp(rgb * 0.12 + noise, 0.0, 1.0)
    elif degradation == "thermal_noise_mid":
        noise = torch.randn(th.shape, generator=gen, dtype=th.dtype) * 0.08
        mean_val = th.mean()
        th = torch.clamp((th - mean_val) * 0.65 + mean_val + noise, 0.0, 1.0)
    elif degradation == "thermal_noise_high":
        noise = torch.randn(th.shape, generator=gen, dtype=th.dtype) * 0.16
        mean_val = th.mean()
        th = torch.clamp((th - mean_val) * 0.40 + mean_val + noise, 0.0, 1.0)

    # 3. Temporal Desynchronization -> Spatial Misalignment (horizontal dominant + slight vertical)
    elif degradation.startswith("shift_") and degradation.endswith("px"):
        px = int(degradation.replace("shift_", "").replace("px", ""))
        sign = 1 if (seed % 2 == 0) else -1
        dy = max(1, px // 4) * (1 if ((seed // 2) % 2 == 0) else -1)
        th = _shift_2d(th, dx=sign * px, dy=dy)

    # 4. Local Occlusion
    elif degradation == "rgb_occ_10":
        rgb = _random_block_occlusion(rgb, 0.10, gen)
    elif degradation == "rgb_occ_25":
        rgb = _random_block_occlusion(rgb, 0.25, gen)
    elif degradation == "rgb_occ_40":
        rgb = _random_block_occlusion(rgb, 0.40, gen)
    elif degradation == "thermal_occ_25":
        th = _random_block_occlusion(th, 0.25, gen)
    elif degradation == "dual_occ_20":
        # Non-overlapping occlusion: RGB occluded on left half, Thermal occluded on right half
        rgb = _random_block_occlusion(rgb, 0.20, gen, region="left")
        th = _random_block_occlusion(th, 0.20, gen, region="right")
    else:
        raise ValueError(f"Unknown degradation preset: '{degradation}'")

    return rgb, th, rgb_missing, th_missing
