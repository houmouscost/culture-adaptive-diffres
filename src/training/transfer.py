"""
Transfer Learning: Fine-tune a GTZAN-pretrained model on custom datasets.
=========================================================================
Strategy:
  1. Load GTZAN-pretrained checkpoint
  2. Replace classification head for new number of classes
  3. Progressive unfreezing:
     - Phase 1: freeze backbone + DiffRes, train only head
     - Phase 2: unfreeze everything with differential LR
  4. Optionally keep or reinitialize DiffRes/freq-warping
     (the learned resolution may or may not transfer)
"""

import torch
import torch.nn as nn

from ..models.classifier import CultureAdaptiveDiffResClassifier, ClassificationHead
from .trainer import Trainer, CosineWarmupScheduler


def load_pretrained_and_adapt(
    cfg: dict,
    pretrained_path: str,
    device: torch.device,
) -> CultureAdaptiveDiffResClassifier:
    """Load a pretrained model and adapt it for transfer learning.

    Parameters
    ----------
    cfg : dict
        Config for the TARGET dataset (may differ in num_classes).
    pretrained_path : str
        Path to GTZAN-trained checkpoint.
    device : torch.device

    Returns
    -------
    model : CultureAdaptiveDiffResClassifier, adapted for new task
    """
    # Load checkpoint
    ckpt = torch.load(pretrained_path, map_location='cpu', weights_only=False)
    source_cfg = ckpt['config']

    # Build model with source config first (to load weights)
    source_model = CultureAdaptiveDiffResClassifier(source_cfg)
    source_model.load_state_dict(ckpt['model_state_dict'], strict=False)

    print(f"[Transfer] Loaded pretrained model from {pretrained_path}")
    print(f"  Source: {source_cfg['classifier']['num_classes']} classes, "
          f"val_acc={ckpt.get('best_val_acc', 'N/A')}")
    print(f"  Target: {cfg['classifier']['num_classes']} classes")

    # Build target model
    target_model = CultureAdaptiveDiffResClassifier(cfg)

    # Transfer weights for shared components
    # (all except classification head)
    source_state = source_model.state_dict()
    target_state = target_model.state_dict()

    transferred = 0
    skipped = 0
    for key in source_state:
        if key in target_state:
            if 'classifier' in key:
                # Skip classifier head (different num_classes)
                skipped += 1
                continue
            if source_state[key].shape == target_state[key].shape:
                target_state[key] = source_state[key]
                transferred += 1
            else:
                skipped += 1
        else:
            skipped += 1

    target_model.load_state_dict(target_state, strict=False)
    print(f"  Transferred: {transferred} tensors, Skipped: {skipped}")

    return target_model


class TransferTrainer(Trainer):
    """Extended trainer with progressive unfreezing for transfer learning.

    Phase 1 (epochs 0..freeze_epochs): Only classification head + pooling trained
    Phase 2 (remaining epochs): Everything unfrozen with differential LR
    """

    def __init__(
        self,
        model: CultureAdaptiveDiffResClassifier,
        train_loader,
        val_loader,
        cfg: dict,
        device: torch.device,
    ):
        # Set initial freeze before calling super().__init__
        # (which builds the optimizer)
        self.freeze_epochs = cfg['transfer']['freeze_backbone_epochs']
        self._freeze_backbone(model)

        super().__init__(model, train_loader, val_loader, cfg, device)

    def _freeze_backbone(self, model: nn.Module):
        """Freeze backbone and DiffRes, keep head trainable."""
        for name, param in model.named_parameters():
            if 'classifier' in name or 'pooling' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"[Transfer Phase 1] Frozen backbone. "
              f"Trainable: {trainable:,}/{total:,} params")

    def _unfreeze_all(self):
        """Unfreeze everything with differential learning rates."""
        for param in self.model.parameters():
            param.requires_grad = True

        # Rebuild optimizer with differential LR
        transfer_cfg = self.cfg['transfer']
        param_groups = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if 'backbone' in name:
                lr = transfer_cfg['lr_backbone']
            elif 'diffres' in name or 'freq_warp' in name:
                lr = transfer_cfg['lr_diffres']
            else:
                lr = transfer_cfg['lr_head']
            param_groups.append({'params': param, 'lr': lr})

        self.optimizer = torch.optim.AdamW(
            param_groups, weight_decay=self.cfg['training']['weight_decay']
        )
        self.scheduler = CosineWarmupScheduler(
            self.optimizer,
            warmup_epochs=3,
            total_epochs=self.cfg['training']['epochs'] - self.freeze_epochs,
        )

        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"[Transfer Phase 2] Unfroze all. Trainable: {trainable:,} params")
        print(f"  LR backbone={transfer_cfg['lr_backbone']:.2e}, "
              f"LR head={transfer_cfg['lr_head']:.2e}, "
              f"LR diffres={transfer_cfg['lr_diffres']:.2e}")

    def train(self) -> str:
        """Training loop with progressive unfreezing."""
        epochs = self.cfg['training']['epochs']
        best_ckpt_path = None

        for epoch in range(epochs):
            # Phase transition
            if epoch == self.freeze_epochs:
                print(f"\n{'='*60}")
                print(f"  PHASE 2: Unfreezing all layers at epoch {epoch+1}")
                print(f"{'='*60}\n")
                self._unfreeze_all()

            import time
            t0 = time.time()

            # Train
            train_metrics = self.train_epoch(epoch)

            # Validate
            val_metrics = self.validate(self.val_loader, prefix='val')

            # Scheduler
            if epoch >= self.freeze_epochs:
                self.scheduler.step(epoch - self.freeze_epochs)

            elapsed = time.time() - t0
            current_lr = self.optimizer.param_groups[0]['lr']

            phase = "P1" if epoch < self.freeze_epochs else "P2"
            print(
                f"[{phase}] Epoch {epoch+1}/{epochs} "
                f"| train_loss={train_metrics['train/loss']:.4f} "
                f"| val_acc={val_metrics['val/accuracy']:.3f} "
                f"| val_f1={val_metrics['val/f1_macro']:.3f} "
                f"| lr={current_lr:.2e} "
                f"| time={elapsed:.1f}s"
            )

            for k, v in {**train_metrics, **val_metrics}.items():
                if isinstance(v, (int, float)):
                    self.writer.add_scalar(k, v, epoch)

            # Early stopping
            val_acc = val_metrics['val/accuracy']
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self.patience_counter = 0
                best_ckpt_path = str(self.log_dir / 'best_transfer.pt')
                self._save_checkpoint(best_ckpt_path, epoch, val_metrics)
                print(f"  ★ New best val_acc={val_acc:.4f}")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print(f"\n[Early Stopping] at epoch {epoch+1}")
                    break

        self.writer.close()
        print(f"\n[Transfer Complete] Best val_acc={self.best_val_acc:.4f} "
              f"at epoch {self.best_epoch+1}")
        return best_ckpt_path or str(self.log_dir / 'best_transfer.pt')
