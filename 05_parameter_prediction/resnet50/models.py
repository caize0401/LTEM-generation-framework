"""ResNet50 classifier adapted from LTEM_Factor for the platform 5-channel input.

The original network takes infocus/overfocus/underfocus/color and also predicts
regression targets. This version follows the VGG platform task:
input is overfocus + underfocus + domain, output is K_vector and DMI type.
The ResNet50 encoder, fusion layers, and classification-head layout are kept.
"""
import torch.nn as nn
from torchvision.models import resnet50


def _resnet50_backbone():
    try:
        return resnet50(weights=None)
    except TypeError:
        return resnet50(pretrained=False)


class ResNet50MagClassifier(nn.Module):
    def __init__(self, in_ch=5, n_k=3, n_dmi=2):
        super().__init__()
        backbone = _resnet50_backbone()
        backbone.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.encoder = nn.Sequential(
            nn.Sequential(*list(backbone.children())[:-2]),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )
        self.head_k = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, n_k),
        )
        self.head_dmi = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, n_dmi),
        )

    def forward(self, x):
        h = self.encoder(x)
        h = self.fusion(h)
        return self.head_k(h), self.head_dmi(h)


def build_model(in_ch=5, n_k=3, n_dmi=2, image_size=256):
    return ResNet50MagClassifier(in_ch=in_ch, n_k=n_k, n_dmi=n_dmi)
