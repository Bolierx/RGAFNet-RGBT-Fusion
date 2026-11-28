"""Standard confusion-matrix segmentation metrics for MFNet (9 classes)."""
from typing import Dict, List
import numpy as np
import torch

from src.datasets.mfnet_dataset import MFNET_CLASSES


class SegmentationMeter:
    def __init__(self, num_classes: int = 9, class_names: List[str] = None):
        self.num_classes = num_classes
        self.class_names = class_names or MFNET_CLASSES[:num_classes]
        self.conf_mat = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self) -> None:
        self.conf_mat.fill(0)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """
        Args:
            preds: [B, H, W] int64 predicted class indices
            targets: [B, H, W] int64 ground truth class indices
        """
        preds_np = preds.detach().cpu().numpy().reshape(-1)
        targets_np = targets.detach().cpu().numpy().reshape(-1)
        mask = (targets_np >= 0) & (targets_np < self.num_classes)
        hist = np.bincount(
            self.num_classes * targets_np[mask].astype(np.int64) + preds_np[mask].astype(np.int64),
            minlength=self.num_classes ** 2,
        ).reshape(self.num_classes, self.num_classes)
        self.conf_mat += hist

    def compute(self) -> Dict[str, object]:
        cm = self.conf_mat.astype(np.float64)
        tp = np.diag(cm)
        gt_sum = cm.sum(axis=1)
        pred_sum = cm.sum(axis=0)
        union = gt_sum + pred_sum - tp

        iou = np.where(union > 0, tp / np.maximum(union, 1e-12), np.nan)
        acc = np.where(gt_sum > 0, tp / np.maximum(gt_sum, 1e-12), np.nan)

        miou = float(np.nanmean(iou)) * 100.0
        miou_fg = float(np.nanmean(iou[1:])) * 100.0 if self.num_classes > 1 else miou
        macc = float(np.nanmean(acc)) * 100.0
        pixel_acc = float(tp.sum() / max(cm.sum(), 1.0)) * 100.0

        per_class_iou = {
            name: (float(iou[i]) * 100.0 if not np.isnan(iou[i]) else 0.0)
            for i, name in enumerate(self.class_names)
        }
        per_class_acc = {
            name: (float(acc[i]) * 100.0 if not np.isnan(acc[i]) else 0.0)
            for i, name in enumerate(self.class_names)
        }

        return {
            "mIoU": round(miou, 2),
            "mIoU_fg": round(miou_fg, 2),
            "mAcc": round(macc, 2),
            "pixel_acc": round(pixel_acc, 2),
            "per_class_iou": {k: round(v, 2) for k, v in per_class_iou.items()},
            "per_class_acc": {k: round(v, 2) for k, v in per_class_acc.items()},
        }
