"""
DiffRes: Differentiable Temporal Resolution for Spectrograms
============================================================
Re-implementation based on:
  Liu et al., "Learning Temporal Resolution in Spectrogram for Audio
  Classification," AAAI 2024.

Core idea: learn per-frame importance scores and differentiably resample
the time axis so that musically salient regions receive finer resolution
while silence/sustained notes are compressed.

Two modes:
  - soft  : fully differentiable via continuous interpolation weights
  - hard  : discrete frame selection with straight-through estimator
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class ScoreNetwork(nn.Module):
    """Small CNN that predicts per-frame importance scores.

    Input : (B, C, T, F) spectrogram
    Output: (B, T) positive scores indicating temporal importance
    """

    def __init__(self, in_channels: int = 1, channels: list[int] = [32, 1],
                 kernel_size: int = 3):
        super().__init__()
        layers = []
        ch_in = in_channels
        for ch_out in channels:
            layers.extend([
                nn.Conv2d(ch_in, ch_out, (kernel_size, 1),
                          padding=(kernel_size // 2, 0)),
                nn.BatchNorm2d(ch_out),
                nn.ReLU(inplace=True),
            ])
            ch_in = ch_out
        # Remove last ReLU — we apply softplus externally for positivity
        self.net = nn.Sequential(*layers[:-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, F)
        scores = self.net(x)          # (B, 1, T, F)
        scores = scores.mean(dim=-1)  # (B, 1, T) — pool over frequency
        scores = scores.squeeze(1)    # (B, T)
        return F.softplus(scores) + 1e-6  # ensure strictly positive


class DiffRes(nn.Module):
    """Differentiable Temporal Resolution module.

    Takes a spectrogram (B, C, T, F) and resamples its time axis to
    target_length frames, allocating more resolution to important regions.

    Parameters
    ----------
    in_channels : int
        Number of input channels (1 for mel spectrogram).
    target_length : int
        Number of output time frames.
    scorer_channels : list[int]
        Channel sizes for the score network.
    scorer_kernel : int
        Temporal kernel size for the score network.
    mode : str
        "soft" for fully differentiable, "hard" for STE-based.
    temperature : float
        Temperature for hard mode Gumbel sampling.
    entropy_weight : float
        Regularization weight encouraging non-uniform scores.
    smoothness_weight : float
        Regularization weight penalizing jittery scores.
    """

    def __init__(
        self,
        in_channels: int = 1,
        target_length: int = 256,
        scorer_channels: list[int] = [32, 1],
        scorer_kernel: int = 3,
        mode: str = "soft",
        temperature: float = 1.0,
        entropy_weight: float = 0.01,
        smoothness_weight: float = 0.001,
    ):
        super().__init__()
        self.target_length = target_length
        self.mode = mode
        self.temperature = temperature
        self.entropy_weight = entropy_weight
        self.smoothness_weight = smoothness_weight

        self.scorer = ScoreNetwork(in_channels, scorer_channels, scorer_kernel)

    def _compute_positions(self, scores: torch.Tensor) -> torch.Tensor:
        """Convert importance scores to cumulative position boundaries.

        Parameters
        ----------
        scores : (B, T_in) positive scores

        Returns
        -------
        boundaries : (B, T_in + 1) cumulative boundaries in [0, target_length]
        """
        # Normalize scores so they sum to target_length
        total = scores.sum(dim=-1, keepdim=True)  # (B, 1)
        widths = scores / total * self.target_length  # (B, T_in)

        # Cumulative boundaries: [0, w_0, w_0+w_1, ..., target_length]
        boundaries = torch.zeros(
            scores.shape[0], scores.shape[1] + 1,
            device=scores.device, dtype=scores.dtype
        )
        boundaries[:, 1:] = torch.cumsum(widths, dim=-1)
        return boundaries

    def _soft_resample(
        self, x: torch.Tensor, boundaries: torch.Tensor
    ) -> torch.Tensor:
        """Differentiable resampling via overlap-based interpolation.

        For each output frame j, computes the weighted average of all input
        frames whose allocated region overlaps with [j, j+1).

        Parameters
        ----------
        x : (B, C, T_in, F)
        boundaries : (B, T_in + 1)

        Returns
        -------
        out : (B, C, T_out, F)
        """
        B, C, T_in, F = x.shape
        T_out = self.target_length
        device = x.device

        # Output frame centers: midpoints of [j, j+1) for j in 0..T_out-1
        out_starts = torch.arange(T_out, device=device, dtype=x.dtype)  # (T_out,)
        out_ends = out_starts + 1.0

        # Input frame boundaries
        in_starts = boundaries[:, :-1]  # (B, T_in)
        in_ends = boundaries[:, 1:]     # (B, T_in)

        # Compute overlap between each (output_frame, input_frame) pair
        # overlap(j, i) = max(0, min(out_end_j, in_end_i) - max(out_start_j, in_start_i))
        # Shape: (B, T_out, T_in)
        out_s = out_starts[None, :, None]       # (1, T_out, 1)
        out_e = out_ends[None, :, None]         # (1, T_out, 1)
        in_s = in_starts[:, None, :]            # (B, 1, T_in)
        in_e = in_ends[:, None, :]              # (B, 1, T_in)

        overlap = torch.clamp(
            torch.minimum(out_e, in_e) - torch.maximum(out_s, in_s),
            min=0.0
        )  # (B, T_out, T_in)

        # Normalize to get weights (each output sums to ~1)
        weights = overlap / (overlap.sum(dim=-1, keepdim=True) + 1e-8)

        # Apply weights: (B, T_out, T_in) × (B, T_in, C*F) → (B, T_out, C*F)
        x_flat = rearrange(x, 'b c t f -> b t (c f)')
        out_flat = torch.bmm(weights, x_flat)
        out = rearrange(out_flat, 'b t (c f) -> b c t f', c=C, f=F)

        return out

    def _hard_resample(
        self, x: torch.Tensor, boundaries: torch.Tensor
    ) -> torch.Tensor:
        """Hard resampling: select one input frame per output frame (STE)."""
        B, C, T_in, F = x.shape
        T_out = self.target_length
        device = x.device

        # For each output frame, find the input frame whose center falls
        # closest to the output frame center
        out_centers = torch.arange(T_out, device=device, dtype=x.dtype) + 0.5

        in_centers = (boundaries[:, :-1] + boundaries[:, 1:]) / 2  # (B, T_in)

        # Distance: (B, T_out, T_in)
        dist = (out_centers[None, :, None] - in_centers[:, None, :]).abs()

        # Hard assignment with STE
        hard_idx = dist.argmin(dim=-1)  # (B, T_out)

        # Gather with STE: use soft weights in backward
        if self.training:
            soft_weights = F.softmax(-dist / self.temperature, dim=-1)
            x_flat = rearrange(x, 'b c t f -> b t (c f)')
            soft_out = torch.bmm(soft_weights, x_flat)

            # Hard forward
            hard_out = torch.gather(
                x_flat, 1,
                hard_idx.unsqueeze(-1).expand(-1, -1, C * F)
            )
            # STE: hard forward, soft backward
            out_flat = hard_out + (soft_out - soft_out.detach())
            out = rearrange(out_flat, 'b t (c f) -> b c t f', c=C, f=F)
        else:
            x_flat = rearrange(x, 'b c t f -> b t (c f)')
            out_flat = torch.gather(
                x_flat, 1,
                hard_idx.unsqueeze(-1).expand(-1, -1, C * F)
            )
            out = rearrange(out_flat, 'b t (c f) -> b c t f', c=C, f=F)

        return out

    def compute_regularization(self, scores: torch.Tensor) -> torch.Tensor:
        """Regularization losses for the learned resolution.

        Entropy: encourage non-uniform allocation (some frames should be
        more important than others).
        Smoothness: penalize rapid changes in adjacent scores.
        """
        loss = torch.tensor(0.0, device=scores.device)

        if self.entropy_weight > 0:
            # Negative entropy of normalized scores → encourages peaky distribution
            probs = scores / scores.sum(dim=-1, keepdim=True)
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=-1).mean()
            # Maximize entropy → minimize negative entropy? No — we want
            # NON-uniform, so we maximize negative entropy (minimize entropy)
            # Actually: uniform = max entropy. We want non-uniform = low entropy.
            # But too low → degenerate. Use entropy as-is (encourage moderate).
            # Heuristic: penalize if entropy is too HIGH (too uniform)
            max_entropy = torch.log(torch.tensor(
                scores.shape[-1], device=scores.device, dtype=torch.float))
            loss = loss + self.entropy_weight * (entropy / max_entropy)

        if self.smoothness_weight > 0:
            # L2 penalty on score differences between adjacent frames
            diff = (scores[:, 1:] - scores[:, :-1]).pow(2).mean()
            loss = loss + self.smoothness_weight * diff

        return loss

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """
        Parameters
        ----------
        x : (B, C, T, F) input spectrogram

        Returns
        -------
        resampled : (B, C, target_length, F) resampled spectrogram
        info : dict with 'scores', 'boundaries', 'reg_loss' for visualization
        """
        scores = self.scorer(x)                  # (B, T)
        boundaries = self._compute_positions(scores)  # (B, T+1)

        if self.mode == "soft":
            resampled = self._soft_resample(x, boundaries)
        elif self.mode == "hard":
            resampled = self._hard_resample(x, boundaries)
        else:
            raise ValueError(f"Unknown DiffRes mode: {self.mode}")

        reg_loss = self.compute_regularization(scores)

        info = {
            "scores": scores.detach(),
            "boundaries": boundaries.detach(),
            "reg_loss": reg_loss,
        }
        return resampled, info
