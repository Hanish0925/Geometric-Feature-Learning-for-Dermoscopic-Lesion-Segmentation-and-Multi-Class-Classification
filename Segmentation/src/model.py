"""
Segmentation architectures:
  • UNet      – classic encoder-decoder with symmetric skip connections
  • UNetPlusPlus – nested dense skip connections (U-Net++)

Both accept a single-channel binary mask prediction target.

Architecture reference
----------------------
U-Net:    Ronneberger et al., 2015  (https://arxiv.org/abs/1505.04597)
U-Net++:  Zhou et al., 2018         (https://arxiv.org/abs/1807.10165)
"""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─── Building blocks ──────────────────────────────────────────────────────────


class DoubleConv(nn.Module):
    """(Conv → BN → ReLU) × 2"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """MaxPool → DoubleConv"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_conv(x)


class Up(nn.Module):
    """Bilinear upsample → concat skip → DoubleConv"""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Pad if spatial dims differ (edge cases from odd input sizes)
        if x.shape != skip.shape:
            x = F.pad(x, [0, skip.shape[3] - x.shape[3],
                          0, skip.shape[2] - x.shape[2]])
        return self.conv(torch.cat([skip, x], dim=1))


# ─── U-Net ────────────────────────────────────────────────────────────────────


class UNet(nn.Module):
    """
    Standard U-Net.

    Parameters
    ----------
    in_channels  : number of input image channels (3 for RGB)
    out_channels : number of output channels (1 for binary segmentation)
    features     : list of channel counts at each encoder level
    """

    def __init__(
        self,
        in_channels:  int = 3,
        out_channels: int = 1,
        features:     List[int] = None,
    ):
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256, 512]

        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()

        # Encoder
        self.inc = DoubleConv(in_channels, features[0])
        for i in range(1, len(features)):
            self.encoder.append(Down(features[i - 1], features[i]))

        # Decoder (reverse)
        rev = list(reversed(features))   # [512, 256, 128, 64, 32]
        for i in range(len(rev) - 1):
            self.decoder.append(Up(rev[i], rev[i + 1], rev[i + 1]))

        self.outc = nn.Conv2d(features[0], out_channels, kernel_size=1)

        self._features = features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []

        # Encode
        x = self.inc(x)
        skips.append(x)
        for down in self.encoder:
            x = down(x)
            skips.append(x)

        # Bottleneck is the last skip (deepest encoder output)
        # Decode
        x = skips.pop()    # deepest feature map (bottleneck)
        for up in self.decoder:
            skip = skips.pop()
            x = up(x, skip)

        return self.outc(x)

    def encoder_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return list of encoder feature maps (for GradCAM / embeddings)."""
        feats = []
        x = self.inc(x)
        feats.append(x)
        for down in self.encoder:
            x = down(x)
            feats.append(x)
        return feats


# ─── U-Net++ ──────────────────────────────────────────────────────────────────


class UNetPlusPlus(nn.Module):
    """
    U-Net++ with dense nested skip connections.

    The node notation follows Zhou et al. (2018):
      x^{i,j} – feature map at encoder depth i, aggregation step j
      j=0 → encoder output
      j>0 → upsampled and concatenated from previous nodes

    Encoder depth index: 0 (shallowest) → L-1 (deepest / bottleneck)

    Parameters
    ----------
    in_channels  : RGB input channels
    out_channels : 1 for binary segmentation
    features     : channel sizes per level [f0, f1, ..., fL]
    deep_supervision : average multiple output heads (Zhou et al. default)
    """

    def __init__(
        self,
        in_channels:       int = 3,
        out_channels:      int = 1,
        features:          List[int] = None,
        deep_supervision:  bool = False,
    ):
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256, 512]

        self.deep_supervision = deep_supervision
        L = len(features)      # number of encoder levels
        self.L = L

        # ── Encoder (column j=0) ──────────────────────────────────────────
        self.enc = nn.ModuleList()
        self.enc.append(DoubleConv(in_channels, features[0]))   # x^{0,0}
        for i in range(1, L):
            self.enc.append(
                nn.Sequential(nn.MaxPool2d(2), DoubleConv(features[i - 1], features[i]))
            )

        # ── Dense decoder nodes x^{i, j}  (i < L-1, j >= 1) ────────────
        # We store nodes as a 2-D grid: self.nodes[i][j-1]
        #   in_ch  = features[i+1] (upsampled) + (j) * features[i]
        #            because we concatenate ALL previous nodes at level i
        self.nodes = nn.ModuleList()
        for i in range(L - 1):
            row = nn.ModuleList()
            for j in range(1, L - i):
                in_ch = features[i + 1] + j * features[i]
                row.append(DoubleConv(in_ch, features[i]))
            self.nodes.append(row)

        # Upsamplers x^{i+1, j-1} → spatial size of x^{i,·}
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

        # ── Output heads ──────────────────────────────────────────────────
        if deep_supervision:
            # One output per decoder step at the shallowest level
            self.out_heads = nn.ModuleList([
                nn.Conv2d(features[0], out_channels, kernel_size=1)
                for _ in range(L - 1)
            ])
        else:
            self.out_head = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = self.L

        # Grid: feature_grid[i][j] = x^{i,j}
        feature_grid: List[List[torch.Tensor]] = [[] for _ in range(L)]

        # ── Encode (column j=0) ───────────────────────────────────────────
        for i, enc_block in enumerate(self.enc):
            x = enc_block(x)
            feature_grid[i].append(x)   # x^{i,0}

        # ── Nested decoder ────────────────────────────────────────────────
        # Process column by column (j = 1, 2, ..., L-1)
        for j in range(1, L):
            # Compute new nodes x^{i, j} for i = 0 .. L-1-j
            for i in range(L - j):
                # Upsample from deeper level: x^{i+1, j-1}
                deeper = feature_grid[i + 1][j - 1]
                up = self.up(deeper)
                # Pad if needed
                ref = feature_grid[i][0]
                if up.shape[-2:] != ref.shape[-2:]:
                    up = F.pad(up, [0, ref.shape[3] - up.shape[3],
                                    0, ref.shape[2] - up.shape[2]])

                # Concat with ALL previous nodes at level i: x^{i,0..j-1}
                cat = torch.cat(feature_grid[i][:j] + [up], dim=1)

                # Apply dense conv node
                out = self.nodes[i][j - 1](cat)
                feature_grid[i].append(out)   # x^{i,j}

        # ── Output ────────────────────────────────────────────────────────
        if self.deep_supervision:
            preds = [
                head(feature_grid[0][j])
                for j, head in enumerate(self.out_heads, start=1)
            ]
            return torch.mean(torch.stack(preds, dim=0), dim=0)
        else:
            return self.out_head(feature_grid[0][-1])

    def encoder_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return encoder feature maps (column j=0) for GradCAM."""
        feats = []
        for enc_block in self.enc:
            x = enc_block(x)
            feats.append(x)
        return feats


# ─── Factory ──────────────────────────────────────────────────────────────────


def build_model(arch: str = "unet", features: List[int] = None) -> nn.Module:
    """
    Parameters
    ----------
    arch     : "unet" | "unetpp"
    features : encoder channel sizes (default [32,64,128,256,512])
    """
    features = features or [32, 64, 128, 256, 512]
    if arch == "unet":
        model = UNet(in_channels=3, out_channels=1, features=features)
    elif arch in ("unetpp", "unet++"):
        model = UNetPlusPlus(in_channels=3, out_channels=1, features=features,
                             deep_supervision=False)
    else:
        raise ValueError(f"Unknown architecture '{arch}'. Choose 'unet' or 'unetpp'.")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] {arch}  |  params: {n_params:,}")
    return model
