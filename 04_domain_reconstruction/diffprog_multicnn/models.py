"""
CNN pattern-recognition style network adapted for LTEM magnetic domain reconstruction.

Paper: Kawaguchi et al., npj Comput Mater 7, 20 (2021)
  "Determination of the Dzyaloshinskii-Moriya interaction using pattern
   recognition and machine learning"

Original work trains a CNN to estimate material parameters (D, sigma) from a
magnetic domain image (image -> scalars). Here we keep the CNN pattern-
recognition backbone idea (stacked conv feature extractors), but adapt it to
the supervised reconstruction task: (I, O, U) -> magnetic domain color map.
Architecture: deep CNN encoder (VGG-like) + CNN decoder (no U-Net skips),
emphasizing hierarchical pattern features rather than dense skip fusion.
"""
import torch
import torch.nn as nn


def conv_block(in_ch, out_ch, n_conv=2):
    layers = []
    ch = in_ch
    for _ in range(n_conv):
        layers += [
            nn.Conv2d(ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        ch = out_ch
    return nn.Sequential(*layers)


class CNNEncoderDecoder(nn.Module):
    """VGG-like CNN encoder + progressive decoder for image-to-image."""

    def __init__(self, in_ch=3, out_ch=3, base=64):
        super().__init__()
        # Encoder: pattern recognition style stacked conv + pool
        self.enc1 = conv_block(in_ch, base, 2)          # 256
        self.pool1 = nn.MaxPool2d(2)                    # 128
        self.enc2 = conv_block(base, base * 2, 2)
        self.pool2 = nn.MaxPool2d(2)                    # 64
        self.enc3 = conv_block(base * 2, base * 4, 3)
        self.pool3 = nn.MaxPool2d(2)                    # 32
        self.enc4 = conv_block(base * 4, base * 8, 3)
        self.pool4 = nn.MaxPool2d(2)                    # 16
        self.bottleneck = conv_block(base * 8, base * 8, 3)

        # Decoder: upsample + conv (no skip connections)
        self.up4 = nn.ConvTranspose2d(base * 8, base * 8, 2, stride=2)
        self.dec4 = conv_block(base * 8, base * 4, 2)
        self.up3 = nn.ConvTranspose2d(base * 4, base * 4, 2, stride=2)
        self.dec3 = conv_block(base * 4, base * 2, 2)
        self.up2 = nn.ConvTranspose2d(base * 2, base * 2, 2, stride=2)
        self.dec2 = conv_block(base * 2, base, 2)
        self.up1 = nn.ConvTranspose2d(base, base, 2, stride=2)
        self.dec1 = conv_block(base, base, 2)

        self.head = nn.Sequential(
            nn.Conv2d(base, out_ch, kernel_size=1),
            nn.Tanh(),
        )

    def forward(self, x):
        h = self.pool1(self.enc1(x))
        h = self.pool2(self.enc2(h))
        h = self.pool3(self.enc3(h))
        h = self.pool4(self.enc4(h))
        h = self.bottleneck(h)
        h = self.dec4(self.up4(h))
        h = self.dec3(self.up3(h))
        h = self.dec2(self.up2(h))
        h = self.dec1(self.up1(h))
        return self.head(h)


def build_model(in_ch=3, out_ch=3, base=64):
    return CNNEncoderDecoder(in_ch=in_ch, out_ch=out_ch, base=base)
