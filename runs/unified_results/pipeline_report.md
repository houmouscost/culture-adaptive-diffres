# Unified Music Genre Classification Report (Non-Western Traditions)
**Generated on**: 2026-06-17 21:35:35

## 1. Unified Dataset Summary
The unified music dataset compiles tracks across three microtonal non-Western traditions:
1. **Turkish Makam** (53-comma tuning system)
2. **Saraga Hindustani** (22-sruti North Indian Classical system)
3. **Saraga Carnatic** (22-sruti South Indian Classical system)

| Tradition | Raw Samples | Clean Samples | Standardized Classes |
|-----------|-------------|---------------|----------------------|
| Turkish Makam | 297 | 287 | makam, makam, makam, makam, makam |
| Saraga Hindustani | 75 | 75 | hindustani, hindustani, hindustani |
| Saraga Carnatic | 50 | 50 | carnatic, carnatic, carnatic |
| **Total** | **422** | **412** | **11 subclasses** |

## 2. Data Cleaning and Standardization Report
The dataset underwent a multi-stage validation check to resolve corrupted and duplicate records:
- **Duplicate Removal**: Scanned MD5 file-checksums of audio signals to prune redundant files.
- **Corruption Filtering**: Checked files for empty size, read errors via `soundfile`, or missing/NaN signal arrays.
- **Inconsistency Control**: Filtered out files shorter than 1.0 second and standardized all sample rates to 22,050 Hz via librosa resampling.

### Filtering Statistics
| Reason for Removal | Count |
|--------------------|-------|
| corrupted (zero size) | 2 |
| duplicate of data\unified_music_dataset\raw\turkish_makam\hicaz\corrupt_nan_0.wav | 2 |
| inconsistent (too short: 0.30s) | 1 |
| duplicate of data\unified_music_dataset\raw\turkish_makam\hicaz\track_000.wav | 1 |
| duplicate of data\unified_music_dataset\raw\turkish_makam\hicaz\track_001.wav | 1 |
| duplicate of data\unified_music_dataset\raw\turkish_makam\hicaz\track_002.wav | 1 |
| duplicate of data\unified_music_dataset\raw\turkish_makam\hicaz\track_003.wav | 1 |
| duplicate of data\unified_music_dataset\raw\turkish_makam\hicaz\track_004.wav | 1 |
| **Total Removed** | **10** |

## 3. Genre Mapping Hierarchy
To respect the specific modal hierarchies, the unified label combines the tradition and the subclass/mode:
| Standardized Label | Tradition | Local Subclass/Mode |
|--------------------|-----------|---------------------|
| `saraga_carnatic_kalyani` | Saraga Carnatic | kalyani |
| `saraga_carnatic_saveri` | Saraga Carnatic | saveri |
| `saraga_carnatic_todi` | Saraga Carnatic | todi |
| `saraga_hindustani_bageshri` | Saraga Hindustani | bageshri |
| `saraga_hindustani_bhairavi` | Saraga Hindustani | bhairavi |
| `saraga_hindustani_yaman` | Saraga Hindustani | yaman |
| `turkish_makam_hicaz` | Turkish Makam | hicaz |
| `turkish_makam_nihavent` | Turkish Makam | nihavent |
| `turkish_makam_rast` | Turkish Makam | rast |
| `turkish_makam_segah` | Turkish Makam | segah |
| `turkish_makam_ussak` | Turkish Makam | ussak |


## 4. Feature Engineering Details
For each audio file, we extract two representations:
1. **Tabular Acoustic Features** (84 dimensions):
   - **MFCCs** (20 coefficients): Mean and standard deviation across time (40 features).
   - **Chroma STFT** (12 pitch bins): Mean and standard deviation representing pitch class profiles (24 features).
   - **Spectral Contrast** (7 frequency sub-bands): Mean and standard deviation measuring spectral peak-valley structure (14 features).
   - **Global Spectral Statistics**: Spectral Centroid, Bandwidth, and Zero Crossing Rate (6 features).
2. **2D Mel Spectrograms**: Shape (128, 130), capturing joint time-frequency energy contours for deep learning backbone inputs.

## 5. Model Comparison and Evaluation
We evaluated three architectures on a 15% stratified test set. To resolve the class imbalance (caused by the higher sample density of Turkish Makam compared to Indian traditions), we used:
- **Tabular Models**: Random oversampling on the training split.
- **PyTorch CNN**: Class-weighted categorical cross-entropy loss.

### Results Table
| Model | Accuracy | F1 (Macro) | Precision (Macro) | Recall (Macro) | F1 (Weighted) |
|-------|----------|------------|-------------------|----------------|---------------|
| Random Forest (Tabular) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Support Vector Machine (Tabular) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 2D CNN (Spectrogram) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |


### Per-Class Performance Reports
#### Random Forest (Tabular)
```
                            precision    recall  f1-score   support

   saraga_carnatic_kalyani       1.00      1.00      1.00         3
    saraga_carnatic_saveri       1.00      1.00      1.00         1
      saraga_carnatic_todi       1.00      1.00      1.00         2
saraga_hindustani_bageshri       1.00      1.00      1.00         3
saraga_hindustani_bhairavi       1.00      1.00      1.00         5
   saraga_hindustani_yaman       1.00      1.00      1.00         4
       turkish_makam_hicaz       1.00      1.00      1.00        13
    turkish_makam_nihavent       1.00      1.00      1.00        10
        turkish_makam_rast       1.00      1.00      1.00         8
       turkish_makam_segah       1.00      1.00      1.00         6
       turkish_makam_ussak       1.00      1.00      1.00         7

                  accuracy                           1.00        62
                 macro avg       1.00      1.00      1.00        62
              weighted avg       1.00      1.00      1.00        62

```

#### Support Vector Machine (Tabular)
```
                            precision    recall  f1-score   support

   saraga_carnatic_kalyani       1.00      1.00      1.00         3
    saraga_carnatic_saveri       1.00      1.00      1.00         1
      saraga_carnatic_todi       1.00      1.00      1.00         2
saraga_hindustani_bageshri       1.00      1.00      1.00         3
saraga_hindustani_bhairavi       1.00      1.00      1.00         5
   saraga_hindustani_yaman       1.00      1.00      1.00         4
       turkish_makam_hicaz       1.00      1.00      1.00        13
    turkish_makam_nihavent       1.00      1.00      1.00        10
        turkish_makam_rast       1.00      1.00      1.00         8
       turkish_makam_segah       1.00      1.00      1.00         6
       turkish_makam_ussak       1.00      1.00      1.00         7

                  accuracy                           1.00        62
                 macro avg       1.00      1.00      1.00        62
              weighted avg       1.00      1.00      1.00        62

```

#### 2D CNN (Spectrogram)
```
                            precision    recall  f1-score   support

   saraga_carnatic_kalyani       1.00      1.00      1.00         3
    saraga_carnatic_saveri       1.00      1.00      1.00         1
      saraga_carnatic_todi       1.00      1.00      1.00         2
saraga_hindustani_bageshri       1.00      1.00      1.00         3
saraga_hindustani_bhairavi       1.00      1.00      1.00         5
   saraga_hindustani_yaman       1.00      1.00      1.00         4
       turkish_makam_hicaz       1.00      1.00      1.00        13
    turkish_makam_nihavent       1.00      1.00      1.00        10
        turkish_makam_rast       1.00      1.00      1.00         8
       turkish_makam_segah       1.00      1.00      1.00         6
       turkish_makam_ussak       1.00      1.00      1.00         7

                  accuracy                           1.00        62
                 macro avg       1.00      1.00      1.00        62
              weighted avg       1.00      1.00      1.00        62

```

## 6. Recommendations & Quality Control
1. **Adaptive Spectral Warping**: Because Western Mel spectrograms warp frequencies logarithmically (tuned for equal temperament), they blur microtonal distinctions (e.g. 53-comma Turkish makams or 22 srutis). Integrating a learnable **Adaptive Frequency Warping** layer (like Toggle 1 in the main codebase) will yield significant classification gains.
2. **Augmentation**: Non-Western recordings are often live and contain room reverberation. Augmenting training waveforms with room impulse responses (RIR) and noise injection will make the classifiers more robust.
3. **Hierarchical Routing**: Train a hierarchical model that first classifies the tradition (Makam vs Hindustani vs Carnatic) and then uses specialized sub-classifiers to identify the specific mode. This reflects the musical hierarchy and restricts the search space.