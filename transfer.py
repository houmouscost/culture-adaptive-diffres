#!/usr/bin/env python3
"""
transfer.py — Transfer a GTZAN-trained model to a custom dataset.
==================================================================

Usage:
  # Basic transfer (custom dataset with auto-discovered genres)
  python transfer.py --pretrained runs/diffres_gtzan/best_model.pt \
                     dataset.name=custom \
                     dataset.custom_root=./data/my_genres

  # Transfer with all toggles maintained
  python transfer.py --pretrained runs/all_toggles/best_model.pt \
                     dataset.name=custom \
                     dataset.custom_root=./data/indonesian_gamelan \
                     classifier.num_classes=5 \
                     logging.experiment_name=transfer_gamelan

  # Transfer with custom LR schedule
  python transfer.py --pretrained runs/diffres_gtzan/best_model.pt \
                     dataset.name=custom \
                     dataset.custom_root=./data/turkish_makam \
                     transfer.freeze_backbone_epochs=15 \
                     transfer.lr_backbone=5e-6
"""

import sys
import torch
import random
import numpy as np

from src.utils.config import build_argparser, get_config, get_device
from src.data.dataset import build_dataloaders
from src.training.transfer import load_pretrained_and_adapt, TransferTrainer


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = build_argparser()
    args, overrides = parser.parse_known_args()

    # Load config
    cfg = get_config(args.config, overrides)
    cfg['transfer']['enabled'] = True
    device = get_device(args.device)
    set_seed(cfg['dataset']['seed'])

    pretrained_path = args.pretrained or cfg['transfer'].get('pretrained_path')
    if not pretrained_path:
        print("ERROR: --pretrained path required for transfer learning.")
        print("  Example: python transfer.py --pretrained runs/diffres_gtzan/best_model.pt")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  Adaptive Spectral Resolution — Transfer Learning")
    print(f"  Source: {pretrained_path}")
    print(f"  Target: {cfg['dataset'].get('custom_root', cfg['dataset']['root'])}")
    print(f"  Device: {device}")
    print(f"{'='*60}\n")

    # Build target data FIRST to determine num_classes
    train_loader, val_loader, test_loader, genre_names = build_dataloaders(cfg)

    # Load and adapt pretrained model
    model = load_pretrained_and_adapt(cfg, pretrained_path, device)

    # Update experiment name
    if 'transfer' not in cfg['logging']['experiment_name']:
        cfg['logging']['experiment_name'] = f"transfer_{cfg['logging']['experiment_name']}"

    # Train with progressive unfreezing
    trainer = TransferTrainer(model, train_loader, val_loader, cfg, device)
    best_ckpt = trainer.train()

    # Final evaluation
    print("\n[Final Evaluation on Test Set]")
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)

    test_metrics = trainer.validate(test_loader, prefix='test')

    print(f"\n{'='*60}")
    print(f"  TRANSFER TEST RESULTS")
    print(f"{'='*60}")
    for k, v in sorted(test_metrics.items()):
        if isinstance(v, (int, float)):
            print(f"  {k}: {v:.4f}")
    print(f"{'='*60}\n")

    # Visualizations
    from src.evaluation.visualize import generate_all_visualizations
    viz_dir = str(trainer.log_dir / 'visualizations')
    generate_all_visualizations(model, test_loader, genre_names, viz_dir, device)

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

    print(f"Best checkpoint: {best_ckpt}")


if __name__ == '__main__':
    main()
