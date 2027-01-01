"""AlexNet adapted for 5-channel input and two classification heads."""
import torch.nn as nn
from torchvision.models import alexnet


def _alexnet_backbone():
    try:
        return alexnet(weights=None)
    except TypeError:
        return alexnet(pretrained=False)


class AlexNetMagClassifier(nn.Module):
    def __init__(self, in_ch=5, n_k=3, n_dmi=2):
        super().__init__()
        backbone = _alexnet_backbone()
        backbone.features[0] = nn.Conv2d(in_ch, 64, kernel_size=11, stride=4, padding=2)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.shared = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
        )
        self.head_k = nn.Linear(4096, n_k)
        self.head_dmi = nn.Linear(4096, n_dmi)

    def forward(self, x):
        h = self.features(x)
        h = self.avgpool(h)
        h = h.flatten(1)
        h = self.shared(h)
        return self.head_k(h), self.head_dmi(h)


def build_model(in_ch=5, n_k=3, n_dmi=2, image_size=256):
    return AlexNetMagClassifier(in_ch=in_ch, n_k=n_k, n_dmi=n_dmi)
