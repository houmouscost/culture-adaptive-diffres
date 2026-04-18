"""
Trainer: main training loop for CultureAdaptiveDiffResClassifier.
==================================================================
Handles:
  - Standard training with cross-entropy (+ optional KD, Toggle 3)
  - Mixup augmentation
  - Cosine LR schedule with warmup
  - Early stopping
  - Per-epoch validation with metrics
  - TensorBoard logging
  - Checkpoint saving/loading
"""

import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from ..models.classifier import CultureAdaptiveDiffResClassifier
from ..data.dataset import Mixup, SpecAugment
from ..evaluation.metrics import compute_metrics


class CosineWarmupScheduler:
    """Cosine annealing with linear warmup."""

    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]

    def step(self, epoch: int):
        if epoch < self.warmup_epochs:
            factor = (epoch + 1) / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / max(
                1, self.total_epochs - self.warmup_epochs
            )
            factor = 0.5 * (1 + np.cos(np.pi * progress))

        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg['lr'] = base_lr * factor


class Trainer:
    """Training orchestrator.

    Parameters
    ----------
    model : CultureAdaptiveDiffResClassifier
    train_loader : DataLoader
    val_loader : DataLoader
    cfg : dict
    device : torch.device
    """

    def __init__(
        self,
        model: CultureAdaptiveDiffResClassifier,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict,
        device: torch.device,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.device = device

        train_cfg = cfg['training']

        # Optimizer
        self.optimizer = self._build_optimizer(train_cfg)

        # Scheduler
        self.scheduler = CosineWarmupScheduler(
            self.optimizer,
            warmup_epochs=train_cfg['warmup_epochs'],
            total_epochs=train_cfg['epochs'],
        )

        # Mixup
        self.mixup = Mixup(alpha=train_cfg.get('mixup_alpha', 0.0))
        self.num_classes = cfg['classifier']['num_classes']

        # SpecAugment (applied to spectrograms during training)
        aug_cfg = cfg['augmentation']
        self.spec_augment = SpecAugment(
            time_mask_max=aug_cfg['time_mask_max'],
            freq_mask_max=aug_cfg['freq_mask_max'],
            n_time_masks=aug_cfg['n_time_masks'],
            n_freq_masks=aug_cfg['n_freq_masks'],
        )

        # Logging
        log_cfg = cfg['logging']
        self.log_dir = Path(log_cfg['log_dir']) / log_cfg['experiment_name']
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(self.log_dir))
        self.save_every = log_cfg['save_every']
        self.vis_every = log_cfg['visualize_every']

        # Early stopping
        self.patience = train_cfg['early_stopping_patience']
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.patience_counter = 0

        # Gradient clipping
        self.grad_clip = train_cfg.get('gradient_clip', 0.0)

        # Print toggle status
        self._print_toggle_status()

    def _build_optimizer(self, train_cfg: dict) -> torch.optim.Optimizer:
        """Build optimizer with per-component LR if transfer learning."""
        params = []

        # Group parameters for differential learning rates
        diffres_params = []
        freq_warp_params = []
        backbone_params = []
        head_params = []
        other_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if 'diffres' in name:
                diffres_params.append(param)
            elif 'freq_warp' in name:
                freq_warp_params.append(param)
            elif 'backbone' in name:
                backbone_params.append(param)
            elif 'classifier' in name or 'pooling' in name:
                head_params.append(param)
            else:
                other_params.append(param)

        lr = train_cfg['lr']
        param_groups = [
            {'params': backbone_params, 'lr': lr, 'name': 'backbone'},
            {'params': head_params, 'lr': lr, 'name': 'head'},
        ]
        if diffres_params:
            param_groups.append(
                {'params': diffres_params, 'lr': lr, 'name': 'diffres'}
            )
        if freq_warp_params:
            param_groups.append(
                {'params': freq_warp_params, 'lr': lr, 'name': 'freq_warp'}
            )
        if other_params:
            param_groups.append(
                {'params': other_params, 'lr': lr, 'name': 'other'}
            )

        if train_cfg['optimizer'] == 'adamw':
            return torch.optim.AdamW(
                param_groups, weight_decay=train_cfg['weight_decay']
            )
        elif train_cfg['optimizer'] == 'sgd':
            return torch.optim.SGD(
                param_groups, momentum=0.9,
                weight_decay=train_cfg['weight_decay']
            )
        else:
            return torch.optim.Adam(
                param_groups, weight_decay=train_cfg['weight_decay']
            )

    def _print_toggle_status(self):
        print("\n" + "=" * 60)
        print("  TOGGLE STATUS")
        print("=" * 60)
        print(f"  DiffRes:                    {'ON' if self.model.use_diffres else 'OFF'}")
        print(f"  [1] Frequency Warping:      {'ON' if self.model.use_freq_warp else 'OFF'}")
        print(f"  [2] Hierarchical Pooling:   {'ON' if self.model.use_hier_pool else 'OFF'}")
        print(f"  [3] Knowledge Distillation: {'ON' if self.model.use_kd else 'OFF'}")
        print("=" * 60)
        params = self.model.get_num_params()
        for k, v in params.items():
            print(f"  {k:20s}: {v:>10,} params")
        print("=" * 60 + "\n")

    def train_epoch(self, epoch: int) -> dict:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        kd_losses = []

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}", leave=False)
        for batch_idx, (waveforms, labels) in enumerate(pbar):
            waveforms = waveforms.to(self.device)
            labels = labels.to(self.device)

            # Mixup (applied in waveform space)
            use_mixup = self.cfg['training'].get('mixup_alpha', 0) > 0
            if use_mixup and self.training:
                waveforms, soft_labels = self.mixup(
                    waveforms, labels, self.num_classes
                )
            else:
                soft_labels = None

            # Forward
            output = self.model(waveforms, labels=labels)
            logits = output['logits']

            if soft_labels is not None:
                # Mixup loss
                log_probs = F.log_softmax(logits, dim=-1)
                loss = -(soft_labels * log_probs).sum(dim=-1).mean()
                # Add regularization losses
                info = output['info']
                if info.get('diffres') is not None:
                    loss = loss + info['diffres']['reg_loss']
                if info.get('freq_warp') is not None:
                    loss = loss + info['freq_warp']['reg_loss']
            else:
                loss = output['loss']

            # Backward
            self.optimizer.zero_grad()
            loss.backward()

            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip
                )

            self.optimizer.step()

            # Metrics
            total_loss += loss.item() * waveforms.shape[0]
            preds = logits.argmax(dim=-1)
            total_correct += (preds == labels).sum().item()
            total_samples += waveforms.shape[0]

            # Track KD loss if available
            if output['info'].get('kd'):
                kd_losses.append(output['info']['kd']['kd_loss'].item())

            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc': f"{total_correct / total_samples:.3f}"
            })

        metrics = {
            'train/loss': total_loss / total_samples,
            'train/acc': total_correct / total_samples,
        }
        if kd_losses:
            metrics['train/kd_loss'] = np.mean(kd_losses)

        return metrics

    @torch.no_grad()
    def validate(self, loader: DataLoader, prefix: str = 'val') -> dict:
        """Run validation."""
        self.model.eval()
        all_preds = []
        all_labels = []
        total_loss = 0.0

        for waveforms, labels in loader:
            waveforms = waveforms.to(self.device)
            labels = labels.to(self.device)

            output = self.model(waveforms, labels=labels)
            logits = output['logits']
            loss = output['loss']

            total_loss += loss.item() * waveforms.shape[0]
            all_preds.append(logits.cpu())
            all_labels.append(labels.cpu())

        all_preds = torch.cat(all_preds, dim=0)
        all_labels = torch.cat(all_labels, dim=0)

        metrics = compute_metrics(all_preds, all_labels, prefix=prefix)
        metrics[f'{prefix}/loss'] = total_loss / len(all_labels)

        return metrics

    def train(self) -> str:
        """Full training loop. Returns path to best checkpoint."""
        epochs = self.cfg['training']['epochs']
        best_ckpt_path = None

        for epoch in range(epochs):
            t0 = time.time()

            # Train
            train_metrics = self.train_epoch(epoch)

            # Validate
            val_metrics = self.validate(self.val_loader, prefix='val')

            # Update scheduler
            self.scheduler.step(epoch)

            # Log
            elapsed = time.time() - t0
            current_lr = self.optimizer.param_groups[0]['lr']

            print(
                f"Epoch {epoch+1}/{epochs} "
                f"| train_loss={train_metrics['train/loss']:.4f} "
                f"| train_acc={train_metrics['train/acc']:.3f} "
                f"| val_loss={val_metrics['val/loss']:.4f} "
                f"| val_acc={val_metrics['val/accuracy']:.3f} "
                f"| val_f1={val_metrics['val/f1_macro']:.3f} "
                f"| lr={current_lr:.2e} "
                f"| time={elapsed:.1f}s"
            )

            for k, v in {**train_metrics, **val_metrics}.items():
                if isinstance(v, (int, float)):
                    self.writer.add_scalar(k, v, epoch)
            self.writer.add_scalar('lr', current_lr, epoch)

            # Early stopping
            val_acc = val_metrics['val/accuracy']
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self.patience_counter = 0

                best_ckpt_path = str(self.log_dir / 'best_model.pt')
                self._save_checkpoint(best_ckpt_path, epoch, val_metrics)
                print(f"  ★ New best val_acc={val_acc:.4f}")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print(f"\n[Early Stopping] No improvement for "
                          f"{self.patience} epochs. Best: epoch {self.best_epoch+1}")
                    break

            # Periodic checkpoint
            if (epoch + 1) % self.save_every == 0:
                ckpt_path = str(self.log_dir / f'checkpoint_epoch{epoch+1}.pt')
                self._save_checkpoint(ckpt_path, epoch, val_metrics)

        self.writer.close()
        print(f"\n[Training Complete] Best val_acc={self.best_val_acc:.4f} "
              f"at epoch {self.best_epoch+1}")
        return best_ckpt_path or str(self.log_dir / 'best_model.pt')

    def _save_checkpoint(self, path: str, epoch: int, metrics: dict):
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'config': self.cfg,
            'best_val_acc': self.best_val_acc,
        }, path)
