"""
Backbone architectures for spectrogram classification.
Supports ResNet-18/34, EfficientNet-B0, and MobileNetV3 via timm.
Adapted for single-channel (mono) spectrogram input.
"""

import torch
import torch.nn as nn
import timm


class BackboneWithFeatures(nn.Module):
    """Wraps a timm model to expose intermediate features and final features.

    Parameters
    ----------
    arch : str
        Architecture name: "resnet18", "resnet34", "efficientnet_b0",
        "mobilenetv3_small_100", etc.
    pretrained : bool
        Whether to use ImageNet pretrained weights (cross-modal transfer).
    in_channels : int
        Input channels (1 for mono spectrogram).
    feature_dim : int
        Desired output feature dimension. If the backbone's native dim
        differs, a projection layer is added.
    """

    def __init__(
        self,
        arch: str = "resnet18",
        pretrained: bool = True,
        in_channels: int = 1,
        feature_dim: int = 512,
    ):
        super().__init__()
        self.feature_dim = feature_dim

        # Create base model without classifier
        self.base = timm.create_model(
            arch,
            pretrained=pretrained,
            in_chans=in_channels,
            num_classes=0,       # remove classifier head
            global_pool='',      # remove global pool — we handle it
        )

        # Determine native feature dim
        with torch.no_grad():
            dummy = torch.randn(1, in_channels, 128, 128)
            native_out = self.base(dummy)
            if native_out.dim() == 4:
                self.native_dim = native_out.shape[1]
            elif native_out.dim() == 3:
                self.native_dim = native_out.shape[-1]
            else:
                self.native_dim = native_out.shape[-1]

        # Projection if needed
        if self.native_dim != feature_dim:
            self.projector = nn.Sequential(
                nn.Conv2d(self.native_dim, feature_dim, 1),
                nn.BatchNorm2d(feature_dim),
                nn.ReLU(inplace=True),
            )
        else:
            self.projector = nn.Identity()

        # Hook for intermediate features (for KD)
        self._intermediate_features = None
        self._register_penultimate_hook()

    def _register_penultimate_hook(self):
        """Register hook on the penultimate block for feature distillation."""
        children = list(self.base.children())
        if len(children) >= 2:
            target = children[-2] if isinstance(children[-1], nn.Identity) else children[-1]
            # For ResNet, this is layer4
            if hasattr(self.base, 'layer3'):
                target = self.base.layer3

            def hook_fn(module, input, output):
                self._intermediate_features = output

            target.register_forward_hook(hook_fn)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Parameters
        ----------
        x : (B, C, T, F) spectrogram (after DiffRes)

        Returns
        -------
        features : (B, feature_dim, T', F') spatial features
        intermediate : (B, ...) penultimate features (for KD), or None
        """
        self._intermediate_features = None

        features = self.base(x)
        if features.dim() == 3:
            # (B, N, D) — transformer output, reshape
            B, N, D = features.shape
            H = W = int(N ** 0.5)
            if H * W == N:
                features = features.transpose(1, 2).reshape(B, D, H, W)
            else:
                features = features.transpose(1, 2).unsqueeze(-1)

        features = self.projector(features)
        intermediate = self._intermediate_features

        return features, intermediate


class SimpleGlobalPool(nn.Module):
    """Global average pooling fallback when hierarchical pooling is disabled."""

    def __init__(self, feature_dim: int):
        super().__init__()
        self.output_dim = feature_dim

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.dim() == 4:
            return features.mean(dim=[2, 3])  # (B, D)
        elif features.dim() == 3:
            return features.mean(dim=1)
        return features
