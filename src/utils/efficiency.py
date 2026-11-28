"""Zero-dependency model efficiency profiler: Params, FLOPs (GMACs), Latency, FPS, and Peak VRAM."""
import time
from typing import Dict, Tuple
import torch
import torch.nn as nn


def count_parameters_m(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


def estimate_gflops(
    model: nn.Module,
    rgb_shape: Tuple[int, int, int, int] = (1, 3, 480, 640),
    th_shape: Tuple[int, int, int, int] = (1, 1, 480, 640),
    device: torch.device = torch.device("cpu"),
) -> float:
    """
    Estimate GFLOPs (2 * MACs / 1e9) via lightweight PyTorch forward hooks on Conv2d & Linear layers.
    Requires no external packages (thop/fvcore).
    """
    total_macs = [0]
    hooks = []

    def conv_hook(module: nn.Conv2d, inp, out):
        batch, out_c, out_h, out_w = out.shape
        k_h, k_w = module.kernel_size if isinstance(module.kernel_size, tuple) else (module.kernel_size, module.kernel_size)
        macs_per_out = (module.in_channels // module.groups) * k_h * k_w
        total_macs[0] += batch * out_c * out_h * out_w * macs_per_out

    def linear_hook(module: nn.Linear, inp, out):
        batch = inp[0].shape[0]
        total_macs[0] += batch * module.in_features * module.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()
    rgb = torch.randn(*rgb_shape, device=device)
    th = torch.randn(*th_shape, device=device)
    with torch.no_grad():
        _ = model(rgb, th)

    for h in hooks:
        h.remove()
    if was_training:
        model.train()

    # Report GFLOPs (1 MAC = 2 FLOPs; also commonly reported as GMACs, clearly labeled)
    gflops = (2.0 * total_macs[0]) / 1e9
    return round(gflops, 2)


@torch.no_grad()
def measure_model_efficiency(
    model: nn.Module,
    img_size: Tuple[int, int] = (480, 640),
    device: torch.device = torch.device("cpu"),
    warmup: int = 10,
    runs: int = 50,
    use_amp: bool = False,
) -> Dict[str, float]:
    h, w = img_size
    model = model.to(device).eval()
    params_m = round(count_parameters_m(model), 2)
    gflops = estimate_gflops(model, (1, 3, h, w), (1, 1, h, w), device=device)

    rgb = torch.randn(1, 3, h, w, device=device)
    th = torch.randn(1, 1, h, w, device=device)

    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    autocast_ctx = torch.cuda.amp.autocast(enabled=(is_cuda and use_amp))

    for _ in range(warmup):
        with autocast_ctx:
            _ = model(rgb, th)
    if is_cuda:
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(runs):
        with autocast_ctx:
            _ = model(rgb, th)
    if is_cuda:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    latency_ms = (elapsed / runs) * 1000.0
    fps = 1000.0 / max(latency_ms, 1e-6)
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2) if is_cuda else 0.0
    )

    return {
        "params_M": params_m,
        "GFLOPs": gflops,
        "latency_ms": round(latency_ms, 2),
        "FPS": round(fps, 1),
        "peak_mem_MB": round(peak_mem_mb, 1),
    }
