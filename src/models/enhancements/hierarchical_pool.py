"""
Multi-Scale Hierarchical Pooling — TOGGLE 2
============================================
Inspired by: MAST (ICASSP 2023), HTS-AT (ICASSP 2022)

Motivation:
  After DiffRes adapts temporal resolution and the backbone extracts features,
  a standard global average pool collapses ALL temporal information into one
  vector.  Music, however, has inherent multi-scale structure:
    - Beat level  (~0.5s, ~1–2 frames after DiffRes):  rhythmic accents
    - Bar level   (~2s,   ~8 frames):   harmonic progressions
    - Phrase level (~8s,   ~32 frames):  melodic contour
    - Section     (~30s,  ~128 frames):  global structure (verse/chorus)

  Capturing features at ALL scales simultaneously is critical for genre
  classification — jazz is defined by phrase-level improvisatory contour,
  while EDM is defined by beat-level rhythmic patterns.

Approach:
  Apply temporal pooling at multiple kernel sizes (corresponding to
  different musical scales), then fuse via learnable attention weights.
  This is placed AFTER the backbone and BEFORE the classification head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HierarchicalMultiScalePooling(nn.Module):
    """Multi-scale temporal pooling with learnable fusion.

    Parameters
    ----------
    feature_dim : int
        Dimension of backbone features (channels).
    scales : list[int]
        Temporal pooling kernel sizes. Each pools over a different
        number of frames before global aggregation.
        E.g., [1, 4, 16, 64] captures beat → section scales.
    fusion : str
        How to fuse multi-scale features:
        - "attention": learnable attention over scales
        - "concat": concatenate (increases dim by len(scales)×)
        - "sum": simple sum
    dropout : float
        Dropout rate for attention weights.
    """

    def __init__(
        self,
        feature_dim: int = 512,
        scales: list[int] = [1, 4, 16, 64],
        fusion: str = "attention",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.scales = scales
        self.fusion = fusion

        if fusion == "attention":
            # Learnable query that attends over scale-specific summaries
            self.scale_attention = nn.Sequential(
                nn.Linear(feature_dim, feature_dim // 4),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(feature_dim // 4, 1),
            )
            self.output_dim = feature_dim
        elif fusion == "concat":
            self.output_dim = feature_dim * len(scales)
        elif fusion == "sum":
            self.output_dim = feature_dim
        else:
            raise ValueError(f"Unknown fusion mode: {fusion}")

        # Per-scale projection to normalize representations
        self.scale_projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feature_dim, feature_dim),
                nn.LayerNorm(feature_dim),
                nn.ReLU(inplace=True),
            )
            for _ in scales
        ])

        self.dropout = nn.Dropout(dropout)

    def _pool_at_scale(
        self, features: torch.Tensor, kernel: int
    ) -> torch.Tensor:
        """Pool temporally at a given scale, then globally aggregate.

        Parameters
        ----------
        features : (B, T, D)
        kernel   : int, pooling window size

        Returns
        -------
        pooled : (B, D) global feature at this scale
        """
        B, T, D = features.shape

        if kernel == 1:
            # No local pooling; just global average
            return features.mean(dim=1)

        if kernel > T:
            kernel = T

        # Local average pooling along time
        # Reshape for conv1d: (B, D, T)
        x = features.transpose(1, 2)
        x = F.avg_pool1d(x, kernel_size=kernel, stride=kernel, padding=0)
        # x: (B, D, T//kernel)

        # Global stats: mean + std for richer representation
        mean = x.mean(dim=-1)   # (B, D)
        std = x.std(dim=-1)     # (B, D)

        return mean + std  # (B, D) — additive fusion of moments

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        features : (B, T, D) or (B, D, T)
            Backbone output features. If (B, D, T), will be transposed.

        Returns
        -------
        out : (B, output_dim) aggregated multi-scale features
        """
        if features.dim() == 4:
            # (B, C, H, W) → (B, H*W, C) — flatten spatial dims
            B, C, H, W = features.shape
            features = features.permute(0, 2, 3, 1).reshape(B, H * W, C)
        elif features.dim() == 3 and features.shape[1] < features.shape[2]:
            # Likely (B, D, T) → transpose to (B, T, D)
            features = features.transpose(1, 2)

        # Pool at each scale
        scale_features = []
        for i, (kernel, proj) in enumerate(zip(self.scales, self.scale_projections)):
            pooled = self._pool_at_scale(features, kernel)  # (B, D)
            projected = proj(pooled)  # (B, D)
            scale_features.append(projected)

        if self.fusion == "attention":
            # Stack: (B, n_scales, D)
            stacked = torch.stack(scale_features, dim=1)
            # Attention scores per scale
            scores = self.scale_attention(stacked).squeeze(-1)  # (B, n_scales)
            weights = F.softmax(scores, dim=-1)                 # (B, n_scales)
            weights = self.dropout(weights)
            # Weighted sum
            out = (stacked * weights.unsqueeze(-1)).sum(dim=1)  # (B, D)

        elif self.fusion == "concat":
            out = torch.cat(scale_features, dim=-1)  # (B, D * n_scales)

        elif self.fusion == "sum":
            out = sum(scale_features)  # (B, D)

        return out
