"""
Configuration loading with CLI override support.
"""

import yaml
import argparse
import copy
from pathlib import Path


def load_config(config_path: str) -> dict:
    """Load YAML config file."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    return cfg


def deep_update(base: dict, override: dict) -> dict:
    """Recursively update base dict with override dict."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def parse_cli_overrides(args: list[str]) -> dict:
    """Parse key=value overrides from CLI into nested dict.

    Example: "training.lr=0.001 diffres.target_length=128"
    """
    overrides = {}
    for arg in args:
        if '=' not in arg:
            continue
        key, value = arg.split('=', 1)
        keys = key.split('.')

        # Auto-type the value
        try:
            value = int(value)
        except ValueError:
            try:
                value = float(value)
            except ValueError:
                if value.lower() == 'true':
                    value = True
                elif value.lower() == 'false':
                    value = False

        # Build nested dict
        d = overrides
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value

    return overrides


def get_config(config_path: str = None, overrides: list[str] = None) -> dict:
    """Load config and apply CLI overrides.

    Parameters
    ----------
    config_path : str
        Path to YAML config. Defaults to configs/config.yaml.
    overrides : list[str]
        CLI arguments in "key.subkey=value" format.

    Returns
    -------
    cfg : dict
    """
    if config_path is None:
        config_path = str(Path(__file__).parent.parent.parent / 'configs' / 'config.yaml')

    cfg = load_config(config_path)

    if overrides:
        override_dict = parse_cli_overrides(overrides)
        cfg = deep_update(cfg, override_dict)

    return cfg


def build_argparser() -> argparse.ArgumentParser:
    """Build common argument parser."""
    parser = argparse.ArgumentParser(
        description='Culture-Adaptive DiffRes Training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train on GTZAN with default settings (DiffRes only)
  python train.py

  # Enable Toggle 1 (frequency warping)
  python train.py frequency_warping.enabled=true

  # Enable all toggles
  python train.py frequency_warping.enabled=true \\
                  hierarchical_pooling.enabled=true \\
                  knowledge_distillation.enabled=true

  # Transfer to custom dataset
  python transfer.py --pretrained runs/diffres_gtzan/best_model.pt \\
                     dataset.name=custom dataset.custom_root=./data/my_genres

  # Run ablation (baseline without DiffRes)
  python train.py diffres.enabled=false logging.experiment_name=no_diffres
        """,
    )
    parser.add_argument(
        '--config', type=str, default='configs/config.yaml',
        help='Path to YAML config file'
    )
    parser.add_argument(
        '--pretrained', type=str, default=None,
        help='Path to pretrained checkpoint (for transfer learning)'
    )
    parser.add_argument(
        '--device', type=str, default='auto',
        help='Device: "auto", "cuda", "cpu", "mps"'
    )
    return parser


def get_device(device_str: str = 'auto') -> 'torch.device':
    """Determine the best available device."""
    import torch
    if device_str == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        else:
            return torch.device('cpu')
    return torch.device(device_str)
