"""Section 3.3: torchvision standard models with a regression head.

  resnet18            "large"      11.2 M params after the head swap
  mobilenet_v3_large  "efficient"   4.2 M params after the head swap

pretrained=True  -> ImageNet-1k weights (transfer learning / fine-tuning)
pretrained=False -> random init (trained from scratch, optional experiment)
"""
import torch.nn as nn
from torchvision import models

MODEL_NAMES = ["resnet18", "mobilenet_v3_large"]


def build_model(name: str, pretrained: bool = True):
    """Returns (model, head_module). head_module = the NEW Linear(.,1) layer,
    which gets a higher learning rate than the pretrained backbone."""
    if name == "resnet18":
        w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet18(weights=w)
        m.fc = nn.Linear(m.fc.in_features, 1)          # 512 -> 1
        head = m.fc
    elif name == "mobilenet_v3_large":
        w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        m = models.mobilenet_v3_large(weights=w)
        # classifier = [Linear(960,1280), Hardswish, Dropout(0.2), Linear(1280,1000)]
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, 1)   # 1280 -> 1
        head = m.classifier[3]
    else:
        raise ValueError(f"unknown model {name}; choose from {MODEL_NAMES}")
    # targets are standardised (mean 0, std 1) -> start the head at 0
    nn.init.zeros_(head.bias)
    return m, head


def param_groups(model, head, lr_backbone, lr_head, weight_decay):
    head_ids = {id(p) for p in head.parameters()}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return [{"params": backbone, "lr": lr_backbone, "weight_decay": weight_decay},
            {"params": list(head.parameters()), "lr": lr_head, "weight_decay": weight_decay}]


def set_backbone_trainable(model, head, trainable: bool):
    head_ids = {id(p) for p in head.parameters()}
    for p in model.parameters():
        if id(p) not in head_ids:
            p.requires_grad = trainable
