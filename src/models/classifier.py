"""
AdaptiveSpectralResolutionClassifier
=====================================
Full classification pipeline:

  Raw Audio → Mel Spectrogram
    → [Toggle 1: AdaptiveFrequencyWarping]
    → DiffRes (adaptive temporal resolution)
    → CNN/ViT Backbone
    → [Toggle 2: HierarchicalMultiScalePooling] or GlobalAvgPool
    → Classification Head
    → Logits

  [Toggle 3: KnowledgeDistillation] applies at the loss level during training.

Each toggle can be independently enabled/disabled via config.

Key insight: Adaptive frequency warping provides the largest gains on
non-Western music where tuning systems don't align with Western mel bins.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from typing import Any

from .diffres import DiffRes
from .backbone import BackboneWithFeatures, SimpleGlobalPool
from .enhancements.frequency_warping import AdaptiveFrequencyWarping
from .enhancements.hierarchical_pool import HierarchicalMultiScalePooling
from .enhancements.knowledge_distillation import TeacherWrapper, DistillationLoss


class MelSpectrogramFrontend(nn.Module):
    """On-the-fly mel spectrogram computation from waveform."""

    def __init__(
        self,
        sample_rate: int = 22050,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 128,
        f_min: float = 20.0,
        f_max: float = 11025.0,
    ):
        super().__init__()
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=f_max,
            power=2.0,
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB(
            stype='power', top_db=80
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        waveform : (B, 1, T) or (B, T) raw audio

        Returns
        -------
        spec : (B, 1, time_frames, n_mels) log-mel spectrogram
        """
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(1)
        # torchaudio expects (B, channels, samples)
        mel = self.mel_spec(waveform)         # (B, 1, n_mels, time_frames)
        mel = self.amplitude_to_db(mel)       # convert to dB
        mel = mel.transpose(2, 3)             # (B, 1, time_frames, n_mels)
        return mel


class ClassificationHead(nn.Module):
    """MLP classification head with dropout."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int] = [256],
        num_classes: int = 10,
        dropout: float = 0.3,
    ):
        super().__init__()
        layers = []
        in_d = input_dim
        for h_d in hidden_dims:
            layers.extend([
                nn.Linear(in_d, h_d),
                nn.BatchNorm1d(h_d),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            in_d = h_d
        layers.append(nn.Linear(in_d, num_classes))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class AdaptiveSpectralResolutionClassifier(nn.Module):
    """Complete classification model with all toggleable enhancements.

    Parameters
    ----------
    cfg : dict
        Full configuration dictionary (parsed from config.yaml).
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg

        # --- Mel Spectrogram Frontend ---
        audio_cfg = cfg['audio']
        self.frontend = MelSpectrogramFrontend(
            sample_rate=audio_cfg['sample_rate'],
            n_fft=audio_cfg['n_fft'],
            hop_length=audio_cfg['hop_length'],
            n_mels=audio_cfg['n_mels'],
            f_min=audio_cfg['f_min'],
            f_max=audio_cfg['f_max'],
        )

        # --- Toggle 1: Adaptive Frequency Warping ---
        fw_cfg = cfg['frequency_warping']
        self.use_freq_warp = fw_cfg['enabled']
        if self.use_freq_warp:
            self.freq_warp = AdaptiveFrequencyWarping(
                n_freq_bins=audio_cfg['n_mels'],
                n_control_points=fw_cfg['n_control_points'],
                n_freq_out=fw_cfg['frequency_bins_out'],
                init_mode=fw_cfg['init_mode'],
                deviation_weight=fw_cfg['regularization']['deviation_weight'],
                smoothness_weight=fw_cfg['regularization']['smoothness_weight'],
            )
            backbone_freq = fw_cfg['frequency_bins_out']
        else:
            self.freq_warp = None
            backbone_freq = audio_cfg['n_mels']

        # --- DiffRes ---
        dr_cfg = cfg['diffres']
        self.use_diffres = dr_cfg['enabled']
        if self.use_diffres:
            self.diffres = DiffRes(
                in_channels=1,
                target_length=dr_cfg['target_length'],
                scorer_channels=dr_cfg['scorer_channels'],
                scorer_kernel=dr_cfg['scorer_kernel'],
                mode=dr_cfg['mode'],
                temperature=dr_cfg['temperature'],
                entropy_weight=dr_cfg['regularization']['entropy_weight'],
                smoothness_weight=dr_cfg['regularization']['smoothness_weight'],
            )
        else:
            self.diffres = None

        # --- Backbone ---
        bb_cfg = cfg['backbone']
        self.backbone = BackboneWithFeatures(
            arch=bb_cfg['arch'],
            pretrained=bb_cfg['pretrained_imagenet'],
            in_channels=bb_cfg['in_channels'],
            feature_dim=bb_cfg['feature_dim'],
        )

        # --- Toggle 2: Hierarchical Pooling ---
        hp_cfg = cfg['hierarchical_pooling']
        self.use_hier_pool = hp_cfg['enabled']
        if self.use_hier_pool:
            self.pooling = HierarchicalMultiScalePooling(
                feature_dim=bb_cfg['feature_dim'],
                scales=hp_cfg['scales'],
                fusion=hp_cfg['fusion'],
                dropout=hp_cfg['dropout'],
            )
            pool_dim = self.pooling.output_dim
        else:
            self.pooling = SimpleGlobalPool(bb_cfg['feature_dim'])
            pool_dim = bb_cfg['feature_dim']

        # --- Classification Head ---
        cls_cfg = cfg['classifier']
        self.classifier = ClassificationHead(
            input_dim=pool_dim,
            hidden_dims=cls_cfg['hidden_dims'],
            num_classes=cls_cfg['num_classes'],
            dropout=cls_cfg['dropout'],
        )

        # --- Toggle 3: Knowledge Distillation ---
        kd_cfg = cfg['knowledge_distillation']
        self.use_kd = kd_cfg['enabled']
        if self.use_kd:
            self.teacher = TeacherWrapper(
                arch=kd_cfg['teacher'],
                num_classes=cls_cfg['num_classes'],
                feature_layer=kd_cfg['feature_layer'],
            )
            self.kd_loss_fn = DistillationLoss(
                temperature=kd_cfg['temperature'],
                alpha_kd=kd_cfg['alpha_kd'],
                feature_distill=kd_cfg['feature_distill'],
                student_feat_dim=bb_cfg['feature_dim'],
                teacher_feat_dim=self.teacher.teacher_feat_dim,
            )
        else:
            self.teacher = None
            self.kd_loss_fn = None

    def forward(
        self,
        waveform: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """
        Parameters
        ----------
        waveform : (B, T_samples) or (B, 1, T_samples) raw audio
        labels   : (B,) class labels (optional, needed for KD loss)

        Returns
        -------
        output : dict with keys:
            - 'logits': (B, num_classes)
            - 'loss': scalar total loss (if labels provided)
            - 'info': dict of auxiliary info for visualization/logging
        """
        info = {}

        # 1. Mel spectrogram
        spec = self.frontend(waveform)  # (B, 1, T_frames, F)
        spec_original = spec  # keep for teacher

        # 2. Toggle 1: Frequency warping
        if self.use_freq_warp and self.freq_warp is not None:
            spec, fw_info = self.freq_warp(spec)
            info['freq_warp'] = fw_info
        else:
            info['freq_warp'] = None

        # 3. DiffRes
        if self.use_diffres and self.diffres is not None:
            spec, dr_info = self.diffres(spec)
            info['diffres'] = dr_info
        else:
            info['diffres'] = None

        # 4. Backbone
        features, intermediate_features = self.backbone(spec)

        # 5. Toggle 2: Pooling
        pooled = self.pooling(features)  # (B, pool_dim)

        # 6. Classification
        logits = self.classifier(pooled)

        output = {
            'logits': logits,
            'info': info,
            'features': pooled.detach(),
        }

        # 7. Compute loss if labels provided
        if labels is not None:
            ls = self.cfg['training'].get('label_smoothing', 0.0)

            if self.use_kd and self.teacher is not None and self.training:
                # Toggle 3: KD loss
                teacher_logits, teacher_features = self.teacher(spec_original)
                loss, loss_info = self.kd_loss_fn(
                    student_logits=logits,
                    teacher_logits=teacher_logits,
                    labels=labels,
                    student_features=intermediate_features,
                    teacher_features=teacher_features,
                    label_smoothing=ls,
                )
                info['kd'] = loss_info
            else:
                loss = F.cross_entropy(logits, labels, label_smoothing=ls)

            # Add regularization losses
            if info.get('diffres') is not None:
                loss = loss + info['diffres']['reg_loss']
            if info.get('freq_warp') is not None:
                loss = loss + info['freq_warp']['reg_loss']

            output['loss'] = loss

        return output

    def get_num_params(self) -> dict[str, int]:
        """Count parameters by component."""
        def _count(module):
            return sum(p.numel() for p in module.parameters() if p.requires_grad)

        counts = {
            'frontend': 0,  # no learnable params in mel
            'backbone': _count(self.backbone),
            'classifier': _count(self.classifier),
        }
        if self.diffres is not None:
            counts['diffres'] = _count(self.diffres)
        if self.freq_warp is not None:
            counts['freq_warp'] = _count(self.freq_warp)
        if hasattr(self.pooling, 'scale_attention'):
            counts['hier_pool'] = _count(self.pooling)
        counts['total'] = sum(counts.values())
        return counts
