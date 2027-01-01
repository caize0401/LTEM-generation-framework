"""
SIPRAD-inspired generative network for LTEM magnetic domain reconstruction.

Paper: McCray et al., npj Comput Mater 10, 111 (2024)
  "AI-enabled Lorentz microscopy..." (SIPRAD)

Original SIPRAD uses a Deep Image Prior (DIP, hourglass/encoder-decoder CNN)
to generate magnetic phase from a single defocused LTEM image via a physics
forward model. Here we adapt the same DIP-style U-Net generative backbone to
the supervised task: (I, O, U) -> magnetic domain color map, trained with L1
(+ optional MSE) on paired LTEM_data.
"""
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, norm=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=not norm),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=not norm),
            nn.ReLU(inplace=True),
        ]
        if norm:
            layers.insert(1, nn.BatchNorm2d(out_ch))
            layers.insert(4, nn.BatchNorm2d(out_ch))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DIPGenerator(nn.Module):
    """Hourglass / U-Net style Deep Image Prior generator (SIPRAD backbone)."""

    def __init__(self, in_ch=3, out_ch=3, base=64, depth=4):
        super().__init__()
        self.depth = depth
        self.downs = nn.ModuleList()
        self.pools = nn.ModuleList()
        ch = in_ch
        for i in range(depth):
            out = base * (2 ** i)
            self.downs.append(ConvBlock(ch, out))
            self.pools.append(nn.MaxPool2d(2))
            ch = out

        self.bottleneck = ConvBlock(ch, base * (2 ** depth))

        self.ups = nn.ModuleList()
        self.upconvs = nn.ModuleList()
        ch = base * (2 ** depth)
        for i in range(depth - 1, -1, -1):
            out = base * (2 ** i)
            self.upconvs.append(nn.ConvTranspose2d(ch, out, 2, stride=2))
            self.ups.append(ConvBlock(out * 2, out))
            ch = out

        self.head = nn.Sequential(
            nn.Conv2d(base, out_ch, kernel_size=1),
            nn.Tanh(),
        )

    def forward(self, x):
        skips = []
        h = x
        for down, pool in zip(self.downs, self.pools):
            h = down(h)
            skips.append(h)
            h = pool(h)
        h = self.bottleneck(h)
        for upconv, up, skip in zip(self.upconvs, self.ups, reversed(skips)):
            h = upconv(h)
            if h.shape[-2:] != skip.shape[-2:]:
                h = nn.functional.interpolate(h, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            h = up(torch.cat([h, skip], dim=1))
        return self.head(h)


def build_model(in_ch=3, out_ch=3, base=64, depth=4):
    return DIPGenerator(in_ch=in_ch, out_ch=out_ch, base=base, depth=depth)
