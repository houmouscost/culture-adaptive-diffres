#!/usr/bin/env python3
"""
ablation.py — Systematic ablation study across all toggle combinations.
========================================================================
Runs 2^4 = 16 configurations (DiffRes × FreqWarp × HierPool × KD)
and produces a comparison table + visualization.

This is THE experiment for Paper 1's main results table.

Usage:
  # Full ablation (all 16 configs)
  python ablation.py

  # Quick ablation (6 key configs only)
  python ablation.py --quick

  # Custom dataset ablation
  python ablation.py dataset.name=custom dataset.custom_root=./data/gamelan
"""

import sys
import json
import itertools
from pathlib import Path
from copy import deepcopy

import torch
import random
import numpy as np

from src.utils.config import build_argparser, get_config, get_device, deep_update
from src.data.dataset import build_dataloaders
from src.models.classifier import AdaptiveSpectralResolutionClassifier
from src.training.trainer import Trainer
from src.evaluation.visualize import plot_ablation_comparison


# Key ablation configurations
QUICK_CONFIGS = {
    "Baseline (ResNet18)": {
        "diffres.enabled": False,
        "frequency_warping.enabled": False,
        "hierarchical_pooling.enabled": False,
        "knowledge_distillation.enabled": False,
    },
    "DiffRes only": {
        "diffres.enabled": True,
        "frequency_warping.enabled": False,
        "hierarchical_pooling.enabled": False,
        "knowledge_distillation.enabled": False,
    },
    "DiffRes + FreqWarp": {
        "diffres.enabled": True,
        "frequency_warping.enabled": True,
        "hierarchical_pooling.enabled": False,
        "knowledge_distillation.enabled": False,
    },
    "DiffRes + HierPool": {
        "diffres.enabled": True,
        "frequency_warping.enabled": False,
        "hierarchical_pooling.enabled": True,
        "knowledge_distillation.enabled": False,
    },
    "DiffRes + KD": {
        "diffres.enabled": True,
        "frequency_warping.enabled": False,
        "hierarchical_pooling.enabled": False,
        "knowledge_distillation.enabled": True,
    },
    "All Toggles": {
        "diffres.enabled": True,
        "frequency_warping.enabled": True,
        "hierarchical_pooling.enabled": True,
        "knowledge_distillation.enabled": True,
    },
}


def generate_full_configs() -> dict:
    """Generate all 2^4 toggle combinations."""
    toggles = ['diffres', 'frequency_warping', 'hierarchical_pooling', 'knowledge_distillation']
    configs = {}

    for combo in itertools.product([False, True], repeat=4):
        name_parts = []
        overrides = {}
        for toggle, enabled in zip(toggles, combo):
            overrides[f"{toggle}.enabled"] = enabled
            if enabled:
                short = {
                    'diffres': 'DR',
                    'frequency_warping': 'FW',
                    'hierarchical_pooling': 'HP',
                    'knowledge_distillation': 'KD',
                }[toggle]
                name_parts.append(short)

        name = '+'.join(name_parts) if name_parts else 'Baseline'
        configs[name] = overrides

    return configs


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    """Apply flat key=value overrides to nested config."""
    cfg = deepcopy(cfg)
    for key, value in overrides.items():
        parts = key.split('.')
        d = cfg
        for p in parts[:-1]:
            d = d[p]
        d[parts[-1]] = value
    return cfg


def run_single_config(
    name: str,
    cfg: dict,
    train_loader,
    val_loader,
    test_loader,
    genre_names: list[str],
    device: torch.device,
) -> dict:
    """Train and evaluate a single configuration."""
    print(f"\n{'='*60}")
    print(f"  ABLATION: {name}")
    print(f"{'='*60}\n")

    model = AdaptiveSpectralResolutionClassifier(cfg)
    trainer = Trainer(model, train_loader, val_loader, cfg, device)
    best_ckpt = trainer.train()

    # Load best and test
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)

    test_metrics = trainer.validate(test_loader, prefix='test')

    result = {
        'accuracy': test_metrics['test/accuracy'],
        'f1': test_metrics['test/f1_macro'],
        'f1_weighted': test_metrics['test/f1_weighted'],
        'best_val_acc': ckpt.get('best_val_acc', 0),
        'best_epoch': ckpt.get('epoch', 0),
        'num_params': sum(p.numel() for p in model.parameters()),
    }

    print(f"\n  Result: acc={result['accuracy']:.4f}, "
          f"f1={result['f1']:.4f}, params={result['num_params']:,}")

    return result


def main():
    parser = build_argparser()
    parser.add_argument('--quick', action='store_true',
                        help='Run only 6 key configurations instead of all 16')
    args, overrides = parser.parse_known_args()

    base_cfg = get_config(args.config, overrides)
    device = get_device(args.device)

    # Reduce epochs for ablation
    base_cfg['training']['epochs'] = min(base_cfg['training']['epochs'], 100)
    base_cfg['training']['early_stopping_patience'] = 15

    # Select configs
    configs = QUICK_CONFIGS if args.quick else generate_full_configs()

    # Build data once (shared across all configs)
    train_loader, val_loader, test_loader, genre_names = build_dataloaders(base_cfg)

    # Run all configurations
    all_results = {}
    for name, toggle_overrides in configs.items():
        cfg = apply_overrides(base_cfg, toggle_overrides)
        cfg['logging']['experiment_name'] = f"ablation_{name.replace(' ', '_').replace('+', '_')}"

        random.seed(base_cfg['dataset']['seed'])
        np.random.seed(base_cfg['dataset']['seed'])
        torch.manual_seed(base_cfg['dataset']['seed'])

        try:
            result = run_single_config(
                name, cfg, train_loader, val_loader, test_loader,
                genre_names, device
            )
            all_results[name] = result
        except Exception as e:
            print(f"\n  ERROR in {name}: {e}")
            all_results[name] = {'accuracy': 0, 'f1': 0, 'error': str(e)}

    # Summary
    print(f"\n\n{'='*80}")
    print(f"  ABLATION RESULTS SUMMARY")
    print(f"{'='*80}")
    print(f"  {'Config':<30s} {'Accuracy':>10s} {'F1 (macro)':>12s} {'Params':>12s}")
    print(f"  {'-'*64}")
    for name, r in sorted(all_results.items(), key=lambda x: -x[1].get('accuracy', 0)):
        print(f"  {name:<30s} {r.get('accuracy', 0):>10.4f} "
              f"{r.get('f1', 0):>12.4f} {r.get('num_params', 0):>12,}")
    print(f"{'='*80}\n")

    # Save results
    output_dir = Path(base_cfg['logging']['log_dir']) / 'ablation'
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / 'results.json', 'w') as f:
        json.dump(all_results, f, indent=2, default=str)

    # Generate comparison plot
    plot_ablation_comparison(
        all_results,
        str(output_dir / 'ablation_comparison.png'),
        title=f"Ablation Study: {base_cfg['dataset']['name'].upper()}"
    )

    print(f"Results saved to: {output_dir}/")


if __name__ == '__main__':
    main()
