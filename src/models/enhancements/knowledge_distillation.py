"""
Cross-Model Knowledge Distillation — TOGGLE 3
==============================================
Inspired by: CMKD (Gong et al., 2022), Hinton et al. (2015)

Motivation:
  Pre-trained audio classifiers (PANNs CNN14, AST) use FIXED temporal
  resolution and have learned excellent feature representations from
  large-scale AudioSet pre-training.  Our DiffRes model uses ADAPTIVE
  resolution but starts from scratch on a smaller dataset (GTZAN).

  Key insight from CMKD: CNN and Transformer architectures capture
  complementary features — CNNs focus on local spectral patterns while
  Transformers capture long-range temporal dependencies.  Distilling
  from a fixed-resolution teacher into a DiffRes student lets the
  student learn BETTER temporal resolution while absorbing the teacher's
  rich representational knowledge.

Approach:
  1. Logit-level KD: soft cross-entropy between student/teacher logits
  2. Feature-level KD: MSE between projected intermediate features
  The teacher is frozen during training; only the student updates.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TeacherWrapper(nn.Module):
    """Wraps a pre-trained model as a frozen teacher for distillation.

    The teacher processes the ORIGINAL spectrogram (without DiffRes warping)
    to provide a fixed-resolution reference.

    Parameters
    ----------
    arch : str
        Teacher architecture: "cnn14" or path to checkpoint.
    num_classes : int
        Number of output classes (must match student).
    feature_dim : int
        Feature dimension of the teacher's penultimate layer.
    feature_layer : int
        Which layer to extract features from (-2 = penultimate).
    """

    def __init__(
        self,
        arch: str = "cnn14",
        num_classes: int = 10,
        feature_dim: int = 2048,
        feature_layer: int = -2,
    ):
        super().__init__()
        self.arch = arch
        self.feature_layer = feature_layer
        self._features = None

        self.model, self.teacher_feat_dim = self._build_teacher(
            arch, num_classes
        )

        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False

        self._register_hook()

    def _build_teacher(
        self, arch: str, num_classes: int
    ) -> tuple[nn.Module, int]:
        """Build teacher network.

        For simplicity, we use a ResNet-based teacher that processes
        spectrograms.  In practice, swap with PANNs CNN14 or AST.
        """
        import timm

        if arch == "cnn14":
            # PANNs CNN14-style: use a ResNet34 as a practical stand-in
            # (Replace with actual CNN14 weights when available)
            model = timm.create_model(
                'resnet34', pretrained=True, num_classes=num_classes,
                in_chans=1
            )
            feat_dim = 512
        elif arch == "resnet38":
            model = timm.create_model(
                'resnet34', pretrained=True, num_classes=num_classes,
                in_chans=1
            )
            feat_dim = 512
        else:
            # Load from checkpoint
            checkpoint = torch.load(arch, map_location='cpu', weights_only=False)
            model = checkpoint.get('model', checkpoint)
            feat_dim = 512  # override as needed
        return model, feat_dim

    def _register_hook(self):
        """Register a forward hook on the target layer for feature extraction."""
        layers = list(self.model.children())
        if abs(self.feature_layer) > len(layers):
            self.feature_layer = -2

        target = layers[self.feature_layer]

        def hook_fn(module, input, output):
            self._features = output

        target.register_forward_hook(hook_fn)

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x : (B, C, T, F) spectrogram (original, not DiffRes-resampled)

        Returns
        -------
        logits   : (B, num_classes) teacher predictions
        features : (B, feat_dim, ...) intermediate features
        """
        self.model.eval()
        self._features = None
        logits = self.model(x)
        features = self._features
        return logits, features


class DistillationLoss(nn.Module):
    """Combined logit-level and feature-level knowledge distillation loss.

    Parameters
    ----------
    temperature : float
        Softmax temperature for soft targets.
    alpha_kd : float
        Interpolation weight: alpha*KD + (1-alpha)*CE.
    feature_distill : bool
        Whether to include feature-level distillation.
    student_feat_dim : int
        Student's intermediate feature dimension.
    teacher_feat_dim : int
        Teacher's intermediate feature dimension.
    """

    def __init__(
        self,
        temperature: float = 4.0,
        alpha_kd: float = 0.5,
        feature_distill: bool = True,
        student_feat_dim: int = 512,
        teacher_feat_dim: int = 512,
    ):
        super().__init__()
        self.temperature = temperature
        self.alpha_kd = alpha_kd
        self.feature_distill = feature_distill

        if feature_distill and student_feat_dim != teacher_feat_dim:
            self.feature_projector = nn.Linear(
                student_feat_dim, teacher_feat_dim
            )
        else:
            self.feature_projector = nn.Identity()

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor,
        student_features: torch.Tensor | None = None,
        teacher_features: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> tuple[torch.Tensor, dict]:
        """
        Parameters
        ----------
        student_logits : (B, C) student predictions
        teacher_logits : (B, C) teacher predictions
        labels         : (B,) ground truth labels
        student_features : optional intermediate student features
        teacher_features : optional intermediate teacher features
        label_smoothing  : label smoothing for hard CE loss

        Returns
        -------
        total_loss : scalar
        breakdown  : dict with individual loss terms
        """
        # Hard cross-entropy loss
        ce_loss = F.cross_entropy(
            student_logits, labels, label_smoothing=label_smoothing
        )

        # Soft KD loss (KL divergence on softened distributions)
        T = self.temperature
        student_soft = F.log_softmax(student_logits / T, dim=-1)
        teacher_soft = F.softmax(teacher_logits / T, dim=-1)
        kd_loss = F.kl_div(
            student_soft, teacher_soft, reduction='batchmean'
        ) * (T * T)

        # Combine
        total_loss = self.alpha_kd * kd_loss + (1 - self.alpha_kd) * ce_loss

        breakdown = {
            "ce_loss": ce_loss.detach(),
            "kd_loss": kd_loss.detach(),
        }

        # Feature distillation
        if (self.feature_distill and student_features is not None
                and teacher_features is not None):
            # Adaptive pool both to same shape if needed
            sf = student_features
            tf = teacher_features

            if sf.dim() == 4:
                sf = F.adaptive_avg_pool2d(sf, (1, 1)).flatten(1)
            elif sf.dim() == 3:
                sf = sf.mean(dim=1)

            if tf.dim() == 4:
                tf = F.adaptive_avg_pool2d(tf, (1, 1)).flatten(1)
            elif tf.dim() == 3:
                tf = tf.mean(dim=1)

            sf = self.feature_projector(sf)
            # Normalize both
            sf = F.normalize(sf, dim=-1)
            tf = F.normalize(tf.detach(), dim=-1)

            feat_loss = F.mse_loss(sf, tf)
            total_loss = total_loss + 0.1 * feat_loss
            breakdown["feat_loss"] = feat_loss.detach()

        return total_loss, breakdown
