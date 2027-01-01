"""Vision Transformer adapted for 5-channel input and two classification heads."""
import torch
import torch.nn as nn

try:
    from torchvision.models import vit_b_16 as _tv_vit_b_16
except Exception:  # torchvision 0.9 on the platform has no ViT
    _tv_vit_b_16 = None


class _MLP(nn.Module):
    def __init__(self, hidden, mlp_dim, dropout):
        super().__init__()
        self.fc1 = nn.Linear(hidden, mlp_dim)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(mlp_dim, hidden)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        x = self.drop1(self.act(self.fc1(x)))
        return self.drop2(self.fc2(x))


class _EncoderBlock(nn.Module):
    def __init__(self, hidden, heads, mlp_dim, dropout, attn_dropout):
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden)
        # torch 1.8 MultiheadAttention expects [seq, batch, dim]
        self.self_attention = nn.MultiheadAttention(
            hidden, heads, dropout=attn_dropout
        )
        self.dropout = nn.Dropout(dropout)
        self.ln_2 = nn.LayerNorm(hidden)
        self.mlp = _MLP(hidden, mlp_dim, dropout)

    def forward(self, x):
        h = self.ln_1(x).transpose(0, 1)
        attn, _ = self.self_attention(h, h, h)
        x = x + self.dropout(attn.transpose(0, 1))
        x = x + self.mlp(self.ln_2(x))
        return x


class FallbackViTB16(nn.Module):
    """ViT-B/16 used when torchvision does not provide vit_b_16."""

    def __init__(self, image_size=256, patch_size=16, hidden_dim=768, heads=12,
                 layers=12, mlp_dim=3072, dropout=0.0, attn_dropout=0.0):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(f'image_size {image_size} not divisible by patch {patch_size}')
        self.image_size = image_size
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        n_patches = (image_size // patch_size) ** 2
        self.conv_proj = nn.Conv2d(3, hidden_dim, kernel_size=patch_size, stride=patch_size)
        self.class_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.encoder_pos = nn.Parameter(torch.zeros(1, n_patches + 1, hidden_dim))
        nn.init.trunc_normal_(self.encoder_pos, std=0.02)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.Sequential(*[
            _EncoderBlock(hidden_dim, heads, mlp_dim, dropout, attn_dropout)
            for _ in range(layers)
        ])
        self.ln = nn.LayerNorm(hidden_dim)
        self.heads = nn.Identity()

    def forward(self, x):
        n, _, h, w = x.shape
        if h != self.image_size or w != self.image_size:
            raise ValueError(f'expected {self.image_size}x{self.image_size}, got {h}x{w}')
        x = self.conv_proj(x)
        x = x.reshape(n, self.hidden_dim, -1).permute(0, 2, 1)
        cls = self.class_token.expand(n, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.dropout(x + self.encoder_pos)
        x = self.blocks(x)
        x = self.ln(x)
        return self.heads(x[:, 0])


def _vit_backbone(image_size):
    if _tv_vit_b_16 is not None:
        try:
            return _tv_vit_b_16(weights=None, image_size=image_size)
        except TypeError:
            try:
                return _tv_vit_b_16(pretrained=False, image_size=image_size)
            except TypeError:
                pass
    return FallbackViTB16(image_size=image_size)


class ViTMagClassifier(nn.Module):
    def __init__(self, in_ch=5, n_k=3, n_dmi=2, image_size=256):
        super().__init__()
        if image_size % 16 != 0:
            raise ValueError(f'ViT image_size must be divisible by 16, got {image_size}')
        backbone = _vit_backbone(image_size)
        hidden = backbone.hidden_dim
        patch = getattr(backbone, 'patch_size', 16)
        backbone.conv_proj = nn.Conv2d(
            in_ch, hidden, kernel_size=patch, stride=patch
        )
        self.backbone = backbone
        self.backbone.heads = nn.Identity()
        self.head_k = nn.Linear(hidden, n_k)
        self.head_dmi = nn.Linear(hidden, n_dmi)

    def forward(self, x):
        h = self.backbone(x)
        return self.head_k(h), self.head_dmi(h)


def build_model(in_ch=5, n_k=3, n_dmi=2, image_size=256):
    return ViTMagClassifier(in_ch=in_ch, n_k=n_k, n_dmi=n_dmi, image_size=image_size)
