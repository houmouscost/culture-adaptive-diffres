#!/usr/bin/env python3
"""
test_model.py — Verify model construction and forward pass for all configs.
"""

import sys
import torch
from copy import deepcopy

sys.path.insert(0, '.')
from src.utils.config import get_config


def make_test_config(
    diffres=True, freq_warp=False, hier_pool=False, kd=False
) -> dict:
    """Create a minimal test config."""
    cfg = get_config('configs/config.yaml')
    cfg['diffres']['enabled'] = diffres
    cfg['diffres']['target_length'] = 32  # small for testing
    cfg['frequency_warping']['enabled'] = freq_warp
    cfg['frequency_warping']['frequency_bins_out'] = 64
    cfg['hierarchical_pooling']['enabled'] = hier_pool
    cfg['knowledge_distillation']['enabled'] = kd
    cfg['audio']['n_mels'] = 64
    cfg['backbone']['arch'] = 'resnet18'
    cfg['backbone']['feature_dim'] = 128
    cfg['classifier']['hidden_dims'] = [64]
    cfg['classifier']['num_classes'] = 10
    cfg['training']['label_smoothing'] = 0.0
    return cfg


def test_forward_pass(name, cfg):
    """Test that model builds and forward pass completes."""
    from src.models.classifier import AdaptiveSpectralResolutionClassifier

    print(f"  Testing: {name}...", end=' ')
    try:
        model = AdaptiveSpectralResolutionClassifier(cfg)
        model.eval()

        # Simulate 30s audio at 22050 Hz
        batch_size = 2
        duration_samples = int(cfg['audio']['sample_rate'] * cfg['audio']['duration'])
        waveform = torch.randn(batch_size, duration_samples)
        labels = torch.randint(0, cfg['classifier']['num_classes'], (batch_size,))

        with torch.no_grad():
            output = model(waveform, labels=labels)

        logits = output['logits']
        assert logits.shape == (batch_size, cfg['classifier']['num_classes']), \
            f"Expected ({batch_size}, {cfg['classifier']['num_classes']}), got {logits.shape}"
        assert 'loss' in output, "Missing loss in output"
        assert output['loss'].dim() == 0, "Loss should be scalar"

        params = model.get_num_params()
        print(f"OK (logits={logits.shape}, loss={output['loss'].item():.4f}, "
              f"params={params['total']:,})")
        return True
    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("\n" + "=" * 60)
    print("  Model Construction & Forward Pass Tests")
    print("=" * 60 + "\n")

    configs = {
        "Baseline (no DiffRes)":       make_test_config(diffres=False),
        "DiffRes only":                make_test_config(diffres=True),
        "DiffRes + FreqWarp":          make_test_config(diffres=True, freq_warp=True),
        "DiffRes + HierPool":          make_test_config(diffres=True, hier_pool=True),
        "DiffRes + KD":                make_test_config(diffres=True, kd=True),
        "All toggles":                 make_test_config(diffres=True, freq_warp=True,
                                                         hier_pool=True, kd=True),
    }

    results = {}
    for name, cfg in configs.items():
        results[name] = test_forward_pass(name, cfg)

    print(f"\n{'='*60}")
    passed = sum(results.values())
    total = len(results)
    print(f"  Results: {passed}/{total} passed")
    if passed == total:
        print("  All tests PASSED!")
    else:
        failed = [k for k, v in results.items() if not v]
        print(f"  FAILED: {failed}")
    print(f"{'='*60}\n")

    return 0 if passed == total else 1


if __name__ == '__main__':
    sys.exit(main())
