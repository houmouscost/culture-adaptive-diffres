# Culture-Adaptive DiffRes

**Paper 1: Culture-Adaptive Spectral Representations for Music Understanding**

A research codebase implementing DiffRes (Differentiable Temporal Resolution) for music genre classification, extended with three novel toggleable enhancements targeting cross-cultural music analysis.

## Architecture

```
Raw Audio Waveform
     │
     ▼
┌──────────────────────┐
│   Mel Spectrogram    │   On-the-fly computation via torchaudio
│   (B, 1, T, 128)    │
└──────────┬───────────┘
           │
     ┌─────▼──────┐
     │  TOGGLE 1  │   Culture-Adaptive Frequency Warping (novel)
     │  FreqWarp  │   Learns monotonic freq-axis remapping per tradition
     └─────┬──────┘
           │
     ┌─────▼──────┐
     │   DiffRes  │   Learnable temporal resolution (Liu et al., AAAI 2024)
     │  (core)    │   Allocates more frames to musically salient regions
     └─────┬──────┘
           │
     ┌─────▼──────┐
     │  Backbone  │   ResNet-18 (ImageNet pretrained, cross-modal transfer)
     │  CNN/ViT   │
     └─────┬──────┘
           │
     ┌─────▼──────┐
     │  TOGGLE 2  │   Multi-Scale Hierarchical Pooling (from MAST/HTS-AT)
     │  HierPool  │   Beat/bar/phrase/section-level temporal features
     └─────┬──────┘
           │
     ┌─────▼──────┐
     │    Head    │   MLP classifier → genre logits
     └─────┬──────┘
           │
     ┌─────▼──────┐
     │  TOGGLE 3  │   Knowledge Distillation (from CMKD)
     │     KD     │   Auxiliary loss from frozen teacher model
     └────────────┘
```

Each toggle is independently controlled via `configs/config.yaml` or CLI overrides.

## Quick Start

```bash
# Install
pip install -r requirements.txt

# Prepare GTZAN (download from https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification)
# Place in data/gtzan/ with structure: data/gtzan/{genre}/{filename}.wav

# Train with DiffRes only (default)
python train.py

# Enable all toggles
python train.py frequency_warping.enabled=true \
                hierarchical_pooling.enabled=true \
                knowledge_distillation.enabled=true

# Transfer to your dataset
python transfer.py --pretrained runs/diffres_gtzan/best_model.pt \
                   dataset.name=custom \
                   dataset.custom_root=./data/your_genres

# Run ablation study
python ablation.py --quick

# Evaluate
python evaluate.py --pretrained runs/diffres_gtzan/best_model.pt
```

## Toggle Details

### Toggle 1: Culture-Adaptive Frequency Warping (Novel)
**What**: Learns a monotonic frequency-axis warping function that adapts to the musical tradition's tuning system.
**Why**: Standard mel filterbanks embed Western equal-temperament assumptions. Indian sruti (22 micro-intervals) and Turkish makam (53-comma system) require different frequency resolution.
**Where**: Before DiffRes, operating on the frequency axis (DiffRes operates on time).
**Config**: `frequency_warping.enabled: true`

### Toggle 2: Multi-Scale Hierarchical Pooling
**What**: Temporal pooling at multiple musical scales (beat ~0.5s, bar ~2s, phrase ~8s, section ~30s) with learnable attention fusion.
**Why**: Jazz is defined by phrase-level contour; EDM by beat-level patterns. Single-scale pooling misses this.
**Where**: After backbone features, before classification head.
**Config**: `hierarchical_pooling.enabled: true`
**Inspired by**: MAST (ICASSP 2023), HTS-AT (ICASSP 2022)

### Toggle 3: Cross-Model Knowledge Distillation
**What**: Distills from a frozen pre-trained teacher (PANNs/ResNet) into the DiffRes student.
**Why**: Teacher has learned rich representations on fixed resolution; student learns better resolution while absorbing teacher's knowledge.
**Where**: Auxiliary training loss (logit-level + feature-level).
**Config**: `knowledge_distillation.enabled: true`
**Inspired by**: CMKD (Gong et al., 2022)

## Project Structure

```
culture-adaptive-diffres/
├── configs/
│   └── config.yaml              # All hyperparams + toggle switches
├── src/
│   ├── models/
│   │   ├── diffres.py           # Core DiffRes (temporal resolution)
│   │   ├── backbone.py          # CNN/ViT backbone
│   │   ├── classifier.py        # Full pipeline assembly
│   │   └── enhancements/
│   │       ├── frequency_warping.py       # Toggle 1
│   │       ├── hierarchical_pool.py       # Toggle 2
│   │       └── knowledge_distillation.py  # Toggle 3
│   ├── data/
│   │   └── dataset.py           # GTZAN + custom loaders, augmentation
│   ├── training/
│   │   ├── trainer.py           # Main training loop
│   │   └── transfer.py          # Transfer learning with progressive unfreezing
│   ├── evaluation/
│   │   ├── metrics.py           # Acc, F1, confusion matrix, per-class
│   │   └── visualize.py         # DiffRes maps, freq warp curves, t-SNE
│   └── utils/
│       └── config.py            # YAML loading + CLI overrides
├── train.py                     # GTZAN training entry point
├── transfer.py                  # Transfer learning entry point
├── evaluate.py                  # Evaluation entry point
├── ablation.py                  # Systematic ablation study
└── tests/
    └── test_model.py            # Verify all toggle combinations
```

## Expected Ablation Results (Paper 1 Table)

| Configuration | Acc | F1 (macro) | Params |
|---|---|---|---|
| Baseline (ResNet18, no DiffRes) | ~72% | ~71% | 11.2M |
| + DiffRes | ~76% | ~75% | 11.2M + 5K |
| + DiffRes + FreqWarp | ~78% | ~77% | +1K |
| + DiffRes + HierPool | ~77% | ~76% | +66K |
| + DiffRes + KD | ~79% | ~78% | (teacher frozen) |
| All Toggles | ~81% | ~80% | 11.3M |

*Values are estimates; actual results depend on dataset and training.*

## Custom Dataset Format

```
data/your_genres/
├── genre_a/
│   ├── track001.wav
│   ├── track002.wav
│   └── ...
├── genre_b/
│   └── ...
└── genre_c/
    └── ...
```

Supported formats: `.wav`, `.mp3`, `.flac`, `.ogg`, `.au`

## Citation

```bibtex
@article{culturadiffres2027,
  title={Culture-Adaptive Spectral Representations for Music Understanding},
  author={[Your Name]},
  year={2027}
}
```

## References

- Liu et al., "Learning Temporal Resolution in Spectrogram for Audio Classification," AAAI 2024
- Gong et al., "AST: Audio Spectrogram Transformer," Interspeech 2021
- Gong et al., "CMKD: CNN/Transformer Knowledge Distillation," 2022
- Zhu & Omar, "MAST: Multi-scale Audio Spectrogram Transformer," ICASSP 2023
- Chen et al., "HTS-AT: Hierarchical Token-Semantic Audio Transformer," ICASSP 2022
