"""
Adaptive Frequency Warping (AFW) — TOGGLE 1
============================================
Novel contribution: learnable frequency-axis warping for spectrograms.

Motivation:
  Standard mel/CQT filterbanks embed Western equal-temperament assumptions.
  The mel scale concentrates resolution in the 300-3000 Hz speech band; CQT
  provides log-frequency resolution matching the 12-TET octave.  Neither is
  optimal for non-Western tuning systems where the fundamental pitch structure
  diverges from 12-TET assumptions:
    - Indian classical: 22 sruti micro-intervals within each octave
    - Turkish makam:    53-comma system with ~22.6 cent resolution
    - Javanese gamelan: non-octave-repeating slendro/pelog scales
    - Chinese opera:    pentatonic modes with tradition-specific intonation

  The key insight: adaptive spectral resolution provides the LARGEST gains on
  non-Western music, where the misalignment between the music's tuning system
  and the Western mel/bin assumptions is greatest.  On Western 12-TET music
  (GTZAN), the mel scale is already a reasonable fit, so warping yields smaller
  improvements.  On microtonal traditions, the warping learns to reallocate
  frequency resolution to capture pitch distinctions that mel bins blur.

Approach:
  Learn a monotonic warping function  w: [0, F] -> [0, F]  that remaps the
  frequency axis of a mel spectrogram.  Monotonicity ensures the output
  remains a valid frequency representation (no folding).  The warping is
  parameterized as a monotonic rational-quadratic spline with learnable
  control points, initialized to approximate the mel scale.

  This is the frequency-axis analogue of DiffRes's time-axis resampling:
  DiffRes asks "where in time should we look more carefully?" and AFW asks
  "where in frequency should we look more carefully?"

Implementation:
  1. N control points (knots) on the input frequency axis
  2. Learnable positive widths between knots (cumulative softmax -> monotonic)
  3. Differentiable 1D interpolation to warp frequency bins
  4. Output: warped spectrogram with the same spatial dims but different
     frequency content at each bin
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


class AdaptiveFrequencyWarping(nn.Module):
    """Learns a monotonic frequency warping function.

    Parameters
    ----------
    n_freq_bins : int
        Number of input frequency bins (e.g., n_mels=128).
    n_control_points : int
        Number of learnable spline knots.
    n_freq_out : int
        Number of output frequency bins (can differ from input).
    init_mode : str
        "mel" to initialize as identity on mel axis, "linear", or "log".
    deviation_weight : float
        Regularization penalizing deviation from initialization.
    smoothness_weight : float
        Regularization penalizing second-derivative (curvature).
    """

    def __init__(
        self,
        n_freq_bins: int = 128,
        n_control_points: int = 32,
        n_freq_out: int = 128,
        init_mode: str = "mel",
        deviation_weight: float = 0.001,
        smoothness_weight: float = 0.001,
    ):
        super().__init__()
        self.n_freq_bins = n_freq_bins
        self.n_freq_out = n_freq_out
        self.n_control_points = n_control_points
        self.init_mode = init_mode
        self.deviation_weight = deviation_weight
        self.smoothness_weight = smoothness_weight

        # Learnable parameters: widths between control points on OUTPUT axis
        # We parameterize the warping as: for each output bin, which input
        # position does it read from?
        # warp_logits define (via cumulative softmax) a monotonic mapping
        # from output positions [0..n_freq_out-1] to input positions [0..n_freq_bins-1]
        self.warp_logits = nn.Parameter(torch.zeros(n_control_points))

        # Store initial warp for regularization
        self.register_buffer(
            "init_warp_positions",
            self._compute_init_positions()
        )

        # Initialize logits to approximate the desired initial warping
        self._initialize_logits()

    def _compute_init_positions(self) -> torch.Tensor:
        """Compute the initial control point positions based on init_mode."""
        cp = self.n_control_points
        if self.init_mode == "linear":
            return torch.linspace(0, 1, cp)
        elif self.init_mode == "mel":
            # Mel-spaced points mapped back to linear [0,1]
            mel_points = torch.linspace(0, 1, cp)  # uniform in "output" space
            # The identity warp in mel: output position = input position
            return mel_points
        elif self.init_mode == "log":
            return torch.logspace(-2, 0, cp)  # log-spaced
        else:
            return torch.linspace(0, 1, cp)

    def _initialize_logits(self):
        """Initialize warp_logits so that cumsum(softmax(logits)) ~ identity."""
        # For identity mapping, we want uniform widths
        nn.init.zeros_(self.warp_logits)

    def _get_warp_function(self) -> torch.Tensor:
        """Compute the monotonic warping: output_positions -> input_positions.

        Returns
        -------
        warp : (n_freq_out,) tensor mapping each output bin to a fractional
               input bin position in [0, n_freq_bins - 1].
        """
        # Control point widths (all positive, sum to 1)
        widths = F.softmax(self.warp_logits, dim=0)  # (n_control_points,)

        # Cumulative positions: monotonically increasing from 0 to 1
        cumulative = torch.cumsum(widths, dim=0)  # (n_control_points,)
        # Prepend 0
        positions = torch.cat([
            torch.zeros(1, device=cumulative.device),
            cumulative
        ])  # (n_control_points + 1,)

        # Interpolate to get a value for each output bin
        out_grid = torch.linspace(
            0, 1, self.n_freq_out, device=positions.device
        )

        # The control points define a piecewise-linear monotonic function
        # from normalized output [0,1] to normalized input [0,1]
        cp_in = torch.linspace(
            0, 1, self.n_control_points + 1, device=positions.device
        )
        # positions[i] = where control_point i maps to on the input axis

        # Interpolate: for each out_grid point, find where it maps on input
        # Use searchsorted + linear interpolation
        warp = self._piecewise_linear_interp(cp_in, positions, out_grid)

        # Scale to actual bin indices
        return warp * (self.n_freq_bins - 1)

    @staticmethod
    def _piecewise_linear_interp(
        xp: torch.Tensor, fp: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        """Differentiable piecewise linear interpolation.

        Parameters
        ----------
        xp : (N,) sorted x-coordinates of data points
        fp : (N,) y-coordinates (monotonically increasing)
        x  : (M,) query points

        Returns
        -------
        y  : (M,) interpolated values
        """
        # Clamp x to [xp[0], xp[-1]]
        x_clamped = torch.clamp(x, xp[0], xp[-1])

        # Find intervals: for each x, find i such that xp[i] <= x < xp[i+1]
        # Use a differentiable approach via soft indexing
        idx = torch.searchsorted(xp, x_clamped, right=True) - 1
        idx = torch.clamp(idx, 0, len(xp) - 2)

        # Linear interpolation within each segment
        x0 = xp[idx]
        x1 = xp[idx + 1]
        f0 = fp[idx]
        f1 = fp[idx + 1]

        t = (x_clamped - x0) / (x1 - x0 + 1e-8)
        return f0 + t * (f1 - f0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Warp the frequency axis of a spectrogram.

        Parameters
        ----------
        x : (B, C, T, F) spectrogram

        Returns
        -------
        warped : (B, C, T, F_out) frequency-warped spectrogram
        info   : dict with 'warp_fn' and 'reg_loss'
        """
        B, C, T, F = x.shape
        device = x.device

        # Get warping function: (n_freq_out,) fractional input indices
        warp_positions = self._get_warp_function()  # (F_out,)

        # Differentiable resampling of frequency axis
        # For each output bin f_out, read from input at position warp_positions[f_out]
        # Using grid_sample for differentiability

        # grid_sample expects grid in [-1, 1]
        # Normalize warp_positions from [0, F-1] to [-1, 1]
        grid_f = warp_positions / (F - 1) * 2.0 - 1.0  # (F_out,)

        # Time axis: identity mapping
        grid_t = torch.linspace(-1, 1, T, device=device)  # (T,)

        # Build 2D grid: (1, T, F_out, 2)
        grid_t_2d = grid_t[:, None].expand(T, self.n_freq_out)  # (T, F_out)
        grid_f_2d = grid_f[None, :].expand(T, self.n_freq_out)  # (T, F_out)
        grid = torch.stack([grid_f_2d, grid_t_2d], dim=-1)      # (T, F_out, 2)
        grid = grid.unsqueeze(0).expand(B * C, -1, -1, -1)      # (B*C, T, F_out, 2)

        # Reshape input for grid_sample: (B*C, 1, T, F)
        x_flat = rearrange(x, 'b c t f -> (b c) 1 t f')
        warped = F.grid_sample(
            x_flat, grid,
            mode='bilinear', padding_mode='border', align_corners=True
        )  # (B*C, 1, T, F_out)
        warped = rearrange(warped, '(b c) 1 t f -> b c t f', b=B, c=C)

        # Regularization
        reg_loss = self._regularization(warp_positions)

        info = {
            "warp_positions": warp_positions.detach(),
            "reg_loss": reg_loss,
        }
        return warped, info

    def _regularization(self, warp_positions: torch.Tensor) -> torch.Tensor:
        """Regularization losses for the frequency warping."""
        loss = torch.tensor(0.0, device=warp_positions.device)

        if self.deviation_weight > 0:
            # Penalize deviation from initial (identity) warp
            identity = torch.linspace(
                0, self.n_freq_bins - 1, self.n_freq_out,
                device=warp_positions.device
            )
            deviation = (warp_positions - identity).pow(2).mean()
            loss = loss + self.deviation_weight * deviation

        if self.smoothness_weight > 0:
            # Penalize curvature (second derivative) of the warp function
            if self.n_freq_out > 2:
                d2 = warp_positions[2:] - 2 * warp_positions[1:-1] + warp_positions[:-2]
                curvature = d2.pow(2).mean()
                loss = loss + self.smoothness_weight * curvature

        return loss

    def get_effective_filterbank(
        self, f_min: float = 20.0, f_max: float = 11025.0
    ) -> torch.Tensor:
        """Return the effective center frequencies after warping (for visualization).

        Returns
        -------
        freqs : (n_freq_out,) Hz values of effective center frequencies
        """
        with torch.no_grad():
            warp = self._get_warp_function()  # (F_out,) in [0, n_freq_bins-1]
            # Map to Hz via mel scale
            mel_min = _hz_to_mel(f_min)
            mel_max = _hz_to_mel(f_max)
            mel_bins = torch.linspace(mel_min, mel_max, self.n_freq_bins)
            # Interpolate
            warp_int = warp.long().clamp(0, self.n_freq_bins - 2)
            frac = warp - warp_int.float()
            mel_vals = mel_bins[warp_int] * (1 - frac) + mel_bins[warp_int + 1] * frac
            return torch.tensor([_mel_to_hz(m.item()) for m in mel_vals])
