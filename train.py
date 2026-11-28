#!/usr/bin/env python3
"""Unified training entry point for all RGB-T baselines, published models, RGAFNet, and ablations."""
import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from src.datasets import MFNetDataset
from src.models import build_model, MultiModalSegLoss
from src.utils import SegmentationMeter


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_optimizer(model: torch.nn.Module, model_name: str, lr_backbone: float, lr_head: float, weight_decay: float):
    if model_name == "mfnet":
        return torch.optim.AdamW(model.parameters(), lr=lr_head, weight_decay=weight_decay)

    backbone_params = []
    head_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "encoder" in name:
            backbone_params.append(p)
        else:
            head_params.append(p)
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": lr_backbone})
    if head_params:
        groups.append({"params": head_params, "lr": lr_head})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


@torch.no_grad()
def validate(model, loader, device, use_amp: bool, num_classes: int) -> Dict[str, object]:
    model.eval()
    meter = SegmentationMeter(num_classes=num_classes)
    is_cuda = device.type == "cuda"
    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        thermal = batch["thermal"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=(is_cuda and use_amp)):
            out = model(rgb, thermal)
            preds = out["logits"].argmax(dim=1)
        meter.update(preds, labels)
    return meter.compute()


def parse_args():
    parser = argparse.ArgumentParser(description="Train RGB-T Semantic Segmentation Models on MFNet")
    parser.add_argument("--config", type=str, default="configs/experiments.yaml")
    parser.add_argument("--model", type=str, required=True, help="Model key in configs/experiments.yaml")
    parser.add_argument("--data-dir", type=str, default="data/mfnet")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--log-dir", type=str, default="logs")
    parser.add_argument("--backbone", type=str, default="resnet34", choices=["resnet34", "resnet18"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--img-height", type=int, default=None)
    parser.add_argument("--img-width", type=int, default=None)
    parser.add_argument("--lr-backbone", type=float, default=None)
    parser.add_argument("--lr-head", type=float, default=None)
    parser.add_argument("--mod-drop-prob", type=float, default=None)
    parser.add_argument("--robust-aug", type=str, default=None, choices=["true", "false"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--amp", action="store_true", default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    m_cfg = cfg["models"].get(args.model, {})
    t_cfg = cfg["training"]
    d_cfg = cfg["dataset"]

    epochs = args.epochs if args.epochs is not None else int(m_cfg.get("epochs", t_cfg["epochs"]))
    batch_size = args.batch_size if args.batch_size is not None else int(t_cfg["batch_size"])
    num_workers = args.num_workers if args.num_workers is not None else int(t_cfg["num_workers"])
    img_h = args.img_height if args.img_height is not None else int(d_cfg["img_height"])
    img_w = args.img_width if args.img_width is not None else int(d_cfg["img_width"])
    lr_backbone = args.lr_backbone if args.lr_backbone is not None else float(t_cfg["lr_backbone"])
    lr_head = args.lr_head if args.lr_head is not None else float(m_cfg.get("lr_head", t_cfg["lr_head"]))
    weight_decay = float(t_cfg["weight_decay"])
    seed = args.seed if args.seed is not None else int(t_cfg["seed"])
    mod_drop_prob = (
        args.mod_drop_prob if args.mod_drop_prob is not None else float(m_cfg.get("mod_drop_prob", 0.0))
    )
    if args.robust_aug is not None:
        robust_aug = args.robust_aug == "true"
    else:
        robust_aug = bool(m_cfg.get("robust_aug", False))

    use_amp = bool(t_cfg.get("amp", True))
    if args.amp:
        use_amp = True
    if args.no_amp:
        use_amp = False

    set_seed(seed)
    device = get_device()
    is_cuda = device.type == "cuda"
    use_amp = use_amp and is_cuda

    num_classes = int(d_cfg["num_classes"])
    ckpt_dir = Path(args.checkpoint_dir) / args.model
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[Train] model={args.model} | backbone={args.backbone} | device={device} | "
        f"size=({img_h},{img_w}) | epochs={epochs} | bs={batch_size} | "
        f"amp={use_amp} | mod_drop={mod_drop_prob} | robust_aug={robust_aug}",
        flush=True,
    )

    train_ds = MFNetDataset(
        args.data_dir,
        split="train",
        img_size=(img_h, img_w),
        is_train=True,
        robust_aug=robust_aug,
    )
    val_ds = MFNetDataset(
        args.data_dir,
        split="val",
        img_size=(img_h, img_w),
        is_train=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=is_cuda,
        drop_last=len(train_ds) >= batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=is_cuda,
    )

    model = build_model(
        args.model,
        num_classes=num_classes,
        pretrained=(not args.no_pretrained),
        backbone=args.backbone,
    ).to(device)

    criterion = MultiModalSegLoss(
        num_classes=num_classes,
        dice_weight=float(t_cfg.get("dice_weight", 0.5)),
        aux_weight=float(t_cfg.get("aux_weight", 0.2)),
    )
    optimizer = build_optimizer(model, args.model, lr_backbone, lr_head, weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_epoch = 1
    best_val_miou = -1.0
    history: List[Dict[str, float]] = []

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_miou = float(ckpt.get("best_val_miou", -1.0))
        print(f"[Train] Resumed from {args.resume} at epoch {start_epoch}", flush=True)

    t_start_all = time.time()
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        t0 = time.time()

        for batch in train_loader:
            rgb = batch["rgb"].to(device, non_blocking=True)
            thermal = batch["thermal"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                outputs = model(rgb, thermal, mod_drop_prob=mod_drop_prob)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = running_loss / max(n_batches, 1)

        val_metrics = validate(model, val_loader, device, use_amp=use_amp, num_classes=num_classes)
        val_miou = float(val_metrics["mIoU"])
        val_macc = float(val_metrics["mAcc"])
        ep_time = time.time() - t0

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "val_miou": val_miou,
                "val_macc": val_macc,
                "lr": round(optimizer.param_groups[-1]["lr"], 7),
                "time_s": round(ep_time, 2),
            }
        )

        is_best = val_miou > best_val_miou
        if is_best:
            best_val_miou = val_miou

        state = {
            "model_name": args.model,
            "backbone": args.backbone,
            "num_classes": num_classes,
            "img_size": [img_h, img_w],
            "epoch": epoch,
            "best_val_miou": best_val_miou,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        }
        torch.save(state, ckpt_dir / "last.pth")
        if is_best:
            torch.save(state, ckpt_dir / "best.pth")

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs or is_best:
            mark = " *BEST*" if is_best else ""
            print(
                f"[{args.model}] Ep {epoch:03d}/{epochs:03d} | loss={avg_loss:.4f} | "
                f"val_mIoU={val_miou:.2f}% | val_mAcc={val_macc:.2f}% | {ep_time:.1f}s{mark}",
                flush=True,
            )

        with open(log_dir / f"{args.model}_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    total_min = (time.time() - t_start_all) / 60.0
    print(
        f"[Done] {args.model} finished in {total_min:.2f} min | Best Val mIoU: {best_val_miou:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
