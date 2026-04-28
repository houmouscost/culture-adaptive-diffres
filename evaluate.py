#!/usr/bin/env python3
"""
evaluate.py — Evaluate a trained model and generate all visualizations.
========================================================================

Usage:
  python evaluate.py --pretrained runs/diffres_gtzan/best_model.pt
  python evaluate.py --pretrained runs/transfer_gamelan/best_transfer.pt \
                     dataset.name=custom dataset.custom_root=./data/gamelan
"""

import torch
from src.utils.config import build_argparser, get_config, get_device
from src.data.dataset import build_dataloaders
from src.models.classifier import AdaptiveSpectralResolutionClassifier
from src.evaluation.metrics import compute_metrics, print_classification_report
from src.evaluation.visualize import generate_all_visualizations


def main():
    parser = build_argparser()
    args, overrides = parser.parse_known_args()

    cfg = get_config(args.config, overrides)
    device = get_device(args.device)

    if not args.pretrained:
        print("ERROR: --pretrained required.")
        return

    # Load checkpoint
    ckpt = torch.load(args.pretrained, map_location='cpu', weights_only=False)

    # Use saved config for model architecture, but allow dataset override
    model_cfg = ckpt['config']
    # Apply any CLI overrides (e.g., different dataset)
    from src.utils.config import parse_cli_overrides, deep_update
    if overrides:
        override_dict = parse_cli_overrides(overrides)
        cfg = deep_update(model_cfg, override_dict)
    else:
        cfg = model_cfg

    # Build data
    _, _, test_loader, genre_names = build_dataloaders(cfg)

    # Build and load model
    model = AdaptiveSpectralResolutionClassifier(model_cfg)
    model.load_state_dict(ckpt['model_state_dict'], strict=False)
    model = model.to(device)
    model.eval()

    print(f"\n{'='*60}")
    print(f"  Evaluation: {args.pretrained}")
    print(f"  Epoch: {ckpt.get('epoch', '?')}")
    print(f"  Best val_acc: {ckpt.get('best_val_acc', '?')}")
    print(f"{'='*60}\n")

    # Collect predictions
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for waveforms, labels in test_loader:
            output = model(waveforms.to(device))
            all_logits.append(output['logits'].cpu())
            all_labels.append(labels)

    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)

    # Metrics
    metrics = compute_metrics(
        all_logits, all_labels, prefix='test', genre_names=genre_names
    )

    print(f"\n{'='*60}")
    print(f"  TEST RESULTS")
    print(f"{'='*60}")
    for k, v in sorted(metrics.items()):
        if isinstance(v, (int, float)):
            print(f"  {k}: {v:.4f}")
    print(f"{'='*60}\n")

    print_classification_report(all_logits, all_labels, genre_names)

    # Visualizations
    import os
    viz_dir = os.path.join(os.path.dirname(args.pretrained), 'eval_visualizations')
    generate_all_visualizations(model, test_loader, genre_names, viz_dir, device)
    print(f"\nVisualizations saved to: {viz_dir}/")


if __name__ == '__main__':
    main()
