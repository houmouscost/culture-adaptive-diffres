#!/usr/bin/env python3
"""
train.py — Train CultureAdaptiveDiffRes on GTZAN (or custom dataset).
======================================================================

Usage:
  # Default: DiffRes only (no enhancements)
  python train.py

  # Enable Toggle 1: Culture-Adaptive Frequency Warping
  python train.py frequency_warping.enabled=true

  # Enable Toggle 2: Hierarchical Multi-Scale Pooling
  python train.py hierarchical_pooling.enabled=true

  # Enable Toggle 3: Knowledge Distillation
  python train.py knowledge_distillation.enabled=true

  # Enable all toggles
  python train.py frequency_warping.enabled=true \
                  hierarchical_pooling.enabled=true \
                  knowledge_distillation.enabled=true

  # Full ablation: no DiffRes (plain ResNet baseline)
  python train.py diffres.enabled=false logging.experiment_name=baseline
"""

import sys
import torch
import random
import numpy as np

from src.utils.config import build_argparser, get_config, get_device
from src.data.dataset import build_dataloaders
from src.models.classifier import CultureAdaptiveDiffResClassifier
from src.training.trainer import Trainer


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    parser = build_argparser()
    args, overrides = parser.parse_known_args()

    # Load config with CLI overrides
    cfg = get_config(args.config, overrides)
    device = get_device(args.device)
    set_seed(cfg['dataset']['seed'])

    print(f"\n{'='*60}")
    print(f"  Culture-Adaptive DiffRes — Training on {cfg['dataset']['name'].upper()}")
    print(f"  Device: {device}")
    print(f"{'='*60}\n")

    # Build data
    train_loader, val_loader, test_loader, genre_names = build_dataloaders(cfg)

    # Build model
    model = CultureAdaptiveDiffResClassifier(cfg)

    # Train
    trainer = Trainer(model, train_loader, val_loader, cfg, device)
    best_ckpt = trainer.train()

    # Final evaluation on test set
    print("\n[Final Evaluation on Test Set]")
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)

    test_metrics = trainer.validate(test_loader, prefix='test')

    print(f"\n{'='*60}")
    print(f"  TEST RESULTS")
    print(f"{'='*60}")
    for k, v in sorted(test_metrics.items()):
        if isinstance(v, (int, float)):
            print(f"  {k}: {v:.4f}")
    print(f"{'='*60}\n")

    # Generate visualizations
    from src.evaluation.visualize import generate_all_visualizations
    viz_dir = str(trainer.log_dir / 'visualizations')
    generate_all_visualizations(model, test_loader, genre_names, viz_dir, device)

    # Print per-class report
    from src.evaluation.metrics import print_classification_report
    all_logits, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for waveforms, labels in test_loader:
            output = model(waveforms.to(device))
            all_logits.append(output['logits'].cpu())
            all_labels.append(labels)
    print_classification_report(
        torch.cat(all_logits), torch.cat(all_labels), genre_names
    )

    print(f"Best checkpoint saved: {best_ckpt}")
    print(f"Visualizations saved: {viz_dir}/")


if __name__ == '__main__':
    main()
