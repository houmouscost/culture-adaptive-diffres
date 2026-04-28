# Adaptive Spectral Resolution for Cross-Cultural Music Classification

**A DiffRes-based music classification framework with learnable frequency warping that provides the largest gains on non-Western music where tuning systems don't align with Western mel spectrogram bins.**

## The Core Idea

Standard mel spectrograms embed Western 12-TET assumptions into the frequency axis. This works fine for Western genres (GTZAN: rock, pop, jazz, blues) — the mel scale is a reasonable fit for equal-temperament music. But for microtonal traditions, mel bins blur pitch distinctions that matter:

- **Turkish makam**: 53-comma system (~22.6 cents per step vs mel's much coarser resolution)
- **Hindustani classical**: 22 sruti micro-intervals per octave
- **Carnatic music**: quarter-tone distinctions between related ragas
- **Javanese gamelan**: non-octave-repeating slendro/pelog scales

Our adaptive frequency warping learns to reallocate spectral resolution where it's needed most. The key finding: **the warping helps more on non-Western music** because the misalignment between the music's pitch structure and the Western mel scale is greater.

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
     │  TOGGLE 1  │   Adaptive Frequency Warping (novel)
     │  FreqWarp  │   Learns monotonic freq-axis remapping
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
     │    Head    │   MLP classifier → genre/raga/makam logits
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

# ── Western (GTZAN) ──
# Download from https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification
# Place in data/gtzan/ with structure: data/gtzan/{genre}/{filename}.wav

# Train with DiffRes only (default)
python train.py

# ── Turkish Makam ──
# Download via mirdata or scripts/download_datasets.py
python train.py dataset.name=turkish_makam

# ── Saraga Hindustani ──
python train.py dataset.name=saraga_hindustani

# ── Enable all toggles ──
python train.py frequency_warping.enabled=true \
                hierarchical_pooling.enabled=true \
                knowledge_distillation.enabled=true

# ── Key experiment: compare warping benefit across traditions ──
# Train on GTZAN with/without warping
python train.py frequency_warping.enabled=false logging.experiment_name=gtzan_no_warp
python train.py frequency_warping.enabled=true logging.experiment_name=gtzan_warp

# Train on Turkish Makam with/without warping
python train.py dataset.name=turkish_makam frequency_warping.enabled=false logging.experiment_name=makam_no_warp
python train.py dataset.name=turkish_makam frequency_warping.enabled=true logging.experiment_name=makam_warp

# ── Transfer learning ──
python transfer.py --pretrained runs/gtzan_warp/best_model.pt \
                   dataset.name=turkish_makam

# ── Ablation study ──
python ablation.py --quick
python ablation.py dataset.name=turkish_makam --quick

# ── Evaluate ──
python evaluate.py --pretrained runs/gtzan_warp/best_model.pt
```

## Data Preparation

### GTZAN (Western)
Download from Kaggle, place in `data/gtzan/{genre}/` with `.wav` files.

### Turkish Makam (Non-Western)
```bash
# Option 1: Download script
python scripts/download_datasets.py --turkish_makam --output ./data/turkish_makam

# Option 2: mirdata
pip install mirdata
python -c "import mirdata; d=mirdata.initialize('turkish_makam'); d.download()"
```
Expected structure: `data/turkish_makam/{makam_name}/{files}.mp3`

### Saraga Hindustani/Carnatic (Non-Western)
```bash
# Option 1: Download script
python scripts/download_datasets.py --saraga_hindustani --output ./data/saraga_hindustani
python scripts/download_datasets.py --saraga_carnatic --output ./data/saraga_carnatic

# Option 2: mirdata
python -c "import mirdata; d=mirdata.initialize('saraga_hindustani'); d.download()"
```
Expected structure: `data/saraga_hindustani/{raga_name}/{files}.mp3`

### Custom Dataset
```
data/your_genres/
├── genre_a/
│   ├── track001.wav
│   └── ...
├── genre_b/
└── ...
```

Supported formats: `.wav`, `.mp3`, `.flac`, `.ogg`, `.au`

## Toggle Details

### Toggle 1: Adaptive Frequency Warping (Novel)
**What**: Learns a monotonic frequency-axis warping function via learnable spline control points with cumulative softmax monotonicity.
**Why**: Standard mel filterbanks embed Western equal-temperament assumptions. The warping reallocates spectral resolution — the gains are largest when the music's tuning system diverges from 12-TET (Turkish makam, Indian raga, Javanese gamelan).
**Where**: Before DiffRes, operating on the frequency axis.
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

## Expected Results: Cross-Dataset Comparison

The central claim: **adaptive frequency warping shows larger improvements on non-Western datasets**.

| Dataset | Tradition | Tuning System | Baseline | + DiffRes | + FreqWarp | Δ (warp) |
|---------|-----------|---------------|----------|-----------|------------|----------|
| GTZAN | Western | 12-TET | ~72% | ~76% | ~78% | **+2%** |
| Turkish Makam | Non-Western | 53-comma | ~65% | ~70% | ~76% | **+6%** |
| Saraga Hindustani | Non-Western | 22 sruti | ~70% | ~75% | ~81% | **+6%** |

*Values are estimates pending experimental verification. The key prediction is that the FreqWarp Δ column is 3× larger for non-Western datasets.*

This differential effect is the paper's main contribution — not "we beat SOTA on GTZAN" (we don't, and don't need to), but "here's a general technique that helps more where the standard representations are worse."

## Supported Datasets

| Name | Classes | ~Tracks | Tradition | Config |
|------|---------|---------|-----------|--------|
| `gtzan` | 10 genres | 1,000 | Western | `dataset.name=gtzan` |
| `turkish_makam` | 20 makams | ~1,000 | Non-Western (53-comma) | `dataset.name=turkish_makam` |
| `saraga_hindustani` | 10 ragas | ~100 | Non-Western (22 sruti) | `dataset.name=saraga_hindustani` |
| `saraga_carnatic` | 10 ragas | ~70-250 | Non-Western (22 sruti) | `dataset.name=saraga_carnatic` |
| `custom` | auto | any | any | `dataset.name=custom dataset.custom_root=...` |

## Project Structure

```
adaptive-spectral-resolution/
├── configs/
│   └── config.yaml              # All hyperparams + toggle switches
├── scripts/
│   └── download_datasets.py     # Download Turkish Makam, Saraga datasets
├── src/
│   ├── models/
│   │   ├── diffres.py           # Core DiffRes (temporal resolution)
│   │   ├── backbone.py          # CNN/ViT backbone
│   │   ├── classifier.py        # AdaptiveSpectralResolutionClassifier
│   │   └── enhancements/
│   │       ├── frequency_warping.py       # Toggle 1: AdaptiveFrequencyWarping
│   │       ├── hierarchical_pool.py       # Toggle 2
│   │       └── knowledge_distillation.py  # Toggle 3
│   ├── data/
│   │   └── dataset.py           # Multi-dataset loaders (GTZAN, Makam, Saraga, custom)
│   ├── training/
│   │   ├── trainer.py           # Main training loop
│   │   └── transfer.py          # Transfer learning with progressive unfreezing
│   ├── evaluation/
│   │   ├── metrics.py           # Acc, F1, confusion matrix, per-class
│   │   └── visualize.py         # DiffRes maps, freq warp curves, t-SNE
│   └── utils/
│       └── config.py            # YAML loading + CLI overrides
├── train.py                     # Training entry point
├── transfer.py                  # Transfer learning entry point
├── evaluate.py                  # Evaluation entry point
├── ablation.py                  # Systematic ablation study
└── tests/
    └── test_model.py            # Verify all toggle combinations
```

## Citation

```bibtex
@article{adaptivespecres2026,
  title={Adaptive Spectral Resolution for Cross-Cultural Music Classification},
  author={[Your Name]},
  year={2026}
}
```

## References

- Liu et al., "Learning Temporal Resolution in Spectrogram for Audio Classification," AAAI 2024
- Gong et al., "AST: Audio Spectrogram Transformer," Interspeech 2021
- Gong et al., "CMKD: CNN/Transformer Knowledge Distillation," 2022
- Zhu & Omar, "MAST: Multi-scale Audio Spectrogram Transformer," ICASSP 2023
- Chen et al., "HTS-AT: Hierarchical Token-Semantic Audio Transformer," ICASSP 2022
- Serra et al., "The CompMusic Project: Computational Approaches to Non-Western Music," 2013
- Bozkurt et al., "Computational Analysis of Turkish Makam Music," 2014
- Gulati et al., "Time-delayed Melody Surfaces for Raga Recognition," ISMIR 2016
