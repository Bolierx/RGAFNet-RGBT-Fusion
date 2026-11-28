from .common import MultiModalSegLoss
from .baselines import (
    RGBOnlyNet,
    ThermalOnlyNet,
    EarlyFusionNet,
    LateFusionNet,
    MFNet,
    RTFNet,
)
from .rgafnet import RGAFNet

MODEL_REGISTRY = {
    "rgb_only": RGBOnlyNet,
    "thermal_only": ThermalOnlyNet,
    "early_fusion": EarlyFusionNet,
    "late_fusion": LateFusionNet,
    "mfnet": MFNet,
    "rtfnet": RTFNet,
    "rgafnet": RGAFNet,
    "rgafnet_no_rgm": RGAFNet,
    "rgafnet_no_aam": RGAFNet,
    "rgafnet_no_moddrop": RGAFNet,
}


def build_model(model_name: str, num_classes: int = 9, pretrained: bool = True, backbone: str = "resnet34"):
    name = model_name.lower()
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Available: {list(MODEL_REGISTRY.keys())}")
    if name == "mfnet":
        return MFNet(num_classes=num_classes)
    if name == "rgafnet":
        return RGAFNet(num_classes=num_classes, pretrained=pretrained, backbone=backbone, use_rgm=True, use_aam=True)
    if name == "rgafnet_no_rgm":
        return RGAFNet(num_classes=num_classes, pretrained=pretrained, backbone=backbone, use_rgm=False, use_aam=True)
    if name == "rgafnet_no_aam":
        return RGAFNet(num_classes=num_classes, pretrained=pretrained, backbone=backbone, use_rgm=True, use_aam=False)
    if name == "rgafnet_no_moddrop":
        return RGAFNet(num_classes=num_classes, pretrained=pretrained, backbone=backbone, use_rgm=True, use_aam=True)
    return MODEL_REGISTRY[name](num_classes=num_classes, pretrained=pretrained, backbone=backbone)


__all__ = ["build_model", "MODEL_REGISTRY", "MultiModalSegLoss"]
