#!/usr/bin/env python3
"""
unified_pipeline.py — Unified music genre classification system for non-Western music.
======================================================================================
This script implements a complete end-to-end pipeline:
1. Generates a mock dataset of non-Western traditions (Turkish Makam, Saraga Hindustani,
   and Saraga Carnatic) containing class imbalances, duplicate files, and corrupted records.
2. Runs a data cleaning pipeline to remove duplicates, detect corruption, and filter inconsistencies.
3. Standardizes metadata and maps genres to a clean hierarchy.
4. Performs feature engineering (extracts tabular MFCC, Chroma, Spectral Contrast, and 2D Mel Spectrograms).
5. Address class imbalance via class weighting (DL) and oversampling (tabular ML).
6. Trains and compares three models: Random Forest, Support Vector Machine (SVM), and a PyTorch 2D CNN.
7. Evaluates the models using Accuracy, Precision, Recall, F1-Score, and Confusion Matrices.
8. Generates visualizations (class distribution, confusion matrices, training curves).
9. Generates a comprehensive summary report.
"""

import os
import sys
import hashlib
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import librosa
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
)

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# --- Configuration & Paths ---
DATA_DIR = Path("./data/unified_music_dataset")
RAW_DIR = DATA_DIR / "raw"
CLEAN_DIR = DATA_DIR / "clean"
RESULTS_DIR = Path("./runs/unified_results")

RAW_DIR.mkdir(parents=True, exist_ok=True)
CLEAN_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Define target audio parameters
SAMPLE_RATE = 22050
DURATION = 3.0  # seconds per clip (keeps feature extraction and training fast but valid)
NUM_SAMPLES = int(SAMPLE_RATE * DURATION)

# Define non-Western genres/modes and their frequency properties to synthesize recognizable patterns
CLASS_INFO = {
    # Turkish Makam (tuning: 53-comma system, represented by specific microtonal spacing)
    'makam_hicaz': {'base_freq': 220.0, 'harmonics': [1.0, 1.20, 1.50, 1.80], 'tradition': 'turkish_makam', 'subclass': 'hicaz', 'n_samples': 80},
    'makam_nihavent': {'base_freq': 220.0, 'harmonics': [1.0, 1.25, 1.50, 1.88], 'tradition': 'turkish_makam', 'subclass': 'nihavent', 'n_samples': 65},
    'makam_rast': {'base_freq': 220.0, 'harmonics': [1.0, 1.13, 1.35, 1.50], 'tradition': 'turkish_makam', 'subclass': 'rast', 'n_samples': 55},
    'makam_ussak': {'base_freq': 220.0, 'harmonics': [1.0, 1.15, 1.40, 1.60], 'tradition': 'turkish_makam', 'subclass': 'ussak', 'n_samples': 45},
    'makam_segah': {'base_freq': 220.0, 'harmonics': [1.0, 1.30, 1.45, 1.70], 'tradition': 'turkish_makam', 'subclass': 'segah', 'n_samples': 40},
    
    # Saraga Hindustani (tuning: 22 sruti system)
    'hindustani_bhairavi': {'base_freq': 261.63, 'harmonics': [1.0, 1.07, 1.20, 1.50, 1.60], 'tradition': 'saraga_hindustani', 'subclass': 'bhairavi', 'n_samples': 30},
    'hindustani_yaman': {'base_freq': 261.63, 'harmonics': [1.0, 1.13, 1.27, 1.41, 1.50], 'tradition': 'saraga_hindustani', 'subclass': 'yaman', 'n_samples': 25},
    'hindustani_bageshri': {'base_freq': 261.63, 'harmonics': [1.0, 1.13, 1.20, 1.50, 1.68], 'tradition': 'saraga_hindustani', 'subclass': 'bageshri', 'n_samples': 20},
    
    # Saraga Carnatic (tuning: 22 sruti system)
    'carnatic_kalyani': {'base_freq': 293.66, 'harmonics': [1.0, 1.13, 1.27, 1.42, 1.50, 1.69], 'tradition': 'saraga_carnatic', 'subclass': 'kalyani', 'n_samples': 25},
    'carnatic_todi': {'base_freq': 293.66, 'harmonics': [1.0, 1.07, 1.20, 1.50, 1.60], 'tradition': 'saraga_carnatic', 'subclass': 'todi', 'n_samples': 15},
    'carnatic_saveri': {'base_freq': 293.66, 'harmonics': [1.0, 1.07, 1.35, 1.50, 1.60], 'tradition': 'saraga_carnatic', 'subclass': 'saveri', 'n_samples': 10}
}


# =====================================================================
# 1. Dataset Generation (Mocking)
# =====================================================================

def synthesize_audio(base_freq, harmonics, duration=DURATION, sr=SAMPLE_RATE):
    """Synthesize a structured waveform representing a specific scale/mode."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    waveform = np.zeros_like(t)
    
    # Mix harmonics
    for i, h in enumerate(harmonics):
        freq = base_freq * h
        # Amplitude decays for higher harmonics
        amp = 1.0 / (i + 1)
        waveform += amp * np.sin(2 * np.pi * freq * t)
        
    # Add some subtle modulation to simulate instrumental vibrato
    mod = np.sin(2 * np.pi * 5 * t) * 0.05
    waveform += mod * np.sin(2 * np.pi * base_freq * 1.5 * t)
    
    # Add white noise
    noise = np.random.normal(0, 0.05, len(t))
    waveform += noise
    
    # Normalize to [-0.95, 0.95]
    peak = np.max(np.abs(waveform))
    if peak > 0:
        waveform = 0.95 * (waveform / peak)
        
    return waveform

def generate_dataset():
    """Create raw files representing Turkish Makam and Saraga datasets."""
    print("Generating mock non-Western music datasets...")
    
    generated_files = []
    
    for class_key, info in CLASS_INFO.items():
        tradition = info['tradition']
        subclass = info['subclass']
        n_samples = info['n_samples']
        base_freq = info['base_freq']
        harmonics = info['harmonics']
        
        # Create class subdirectory in raw data folder
        class_dir = RAW_DIR / tradition / subclass
        class_dir.mkdir(parents=True, exist_ok=True)
        
        for idx in range(n_samples):
            # Synthesize clean audio
            y = synthesize_audio(base_freq, harmonics)
            
            # File name
            filename = f"track_{idx:03d}.wav"
            filepath = class_dir / filename
            
            # Save using soundfile
            sf.write(filepath, y, SAMPLE_RATE)
            generated_files.append({
                'original_path': str(filepath),
                'tradition': tradition,
                'subclass': subclass,
                'status': 'clean'
            })
            
    # --- Inject Inconsistencies for Data Cleaning Pipeline ---
    print("Injecting duplicate, corrupted, and inconsistent files for testing the cleaning pipeline...")
    
    # 1. Duplicates: copy 5 existing files to another location/name
    duplicates = generated_files[:5]
    for i, dup in enumerate(duplicates):
        src_path = Path(dup['original_path'])
        dst_path = src_path.parent / f"track_copy_{i:03d}.wav"
        # Copy file content
        with open(src_path, 'rb') as f_in:
            with open(dst_path, 'wb') as f_out:
                f_out.write(f_in.read())
        generated_files.append({
            'original_path': str(dst_path),
            'tradition': dup['tradition'],
            'subclass': dup['subclass'],
            'status': 'duplicate'
        })
        
    # 2. Corrupted files: 5 files containing NaN or empty/zero size
    class_dir = RAW_DIR / "turkish_makam" / "hicaz"
    for idx in range(3):
        # NaN corrupted file
        y = np.array([np.nan] * NUM_SAMPLES)
        filepath = class_dir / f"corrupt_nan_{idx}.wav"
        sf.write(filepath, y, SAMPLE_RATE)
        generated_files.append({
            'original_path': str(filepath),
            'tradition': 'turkish_makam',
            'subclass': 'hicaz',
            'status': 'corrupted_nan'
        })
        
    for idx in range(2):
        # Zero-size / unreadable file
        filepath = class_dir / f"corrupt_empty_{idx}.wav"
        with open(filepath, 'w') as f:
            f.write("")  # Empty file
        generated_files.append({
            'original_path': str(filepath),
            'tradition': 'turkish_makam',
            'subclass': 'hicaz',
            'status': 'corrupted_empty'
        })
        
    # 3. Inconsistent files (too short or wrong sample rate)
    # File that is too short
    y_short = np.random.normal(0, 0.1, int(SAMPLE_RATE * 0.3)) # 0.3s
    short_filepath = class_dir / "inconsistent_short.wav"
    sf.write(short_filepath, y_short, SAMPLE_RATE)
    generated_files.append({
        'original_path': str(short_filepath),
        'tradition': 'turkish_makam',
        'subclass': 'hicaz',
        'status': 'inconsistent_short'
    })
    
    # File with different sample rate
    y_sr = np.random.normal(0, 0.1, int(8000 * 3.0)) # 8kHz
    sr_filepath = class_dir / "inconsistent_sr.wav"
    sf.write(sr_filepath, y_sr, 8000)
    generated_files.append({
        'original_path': str(sr_filepath),
        'tradition': 'turkish_makam',
        'subclass': 'hicaz',
        'status': 'inconsistent_sr'
    })
    
    print(f"Generated {len(generated_files)} total raw entries.")
    return generated_files


# =====================================================================
# 2. Data Cleaning & Standardization Pipeline
# =====================================================================

def calculate_md5(filepath):
    """Calculate MD5 checksum of a file to identify duplicates."""
    hash_md5 = hashlib.md5()
    try:
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    except Exception:
        return None

def clean_and_standardize():
    """Runs data cleaning: removes duplicates, corrupted records, and inconsistent files."""
    print("\nRunning Data Cleaning and Standardization Pipeline...")
    
    # Discover all raw files
    raw_files = []
    for ext in ['*.wav', '*.mp3', '*.flac']:
        for path in RAW_DIR.rglob(ext):
            raw_files.append(path)
            
    cleaning_records = []
    seen_hashes = {}
    
    duplicates_removed = 0
    corrupt_nan_removed = 0
    corrupt_empty_removed = 0
    inconsistent_short_removed = 0
    total_processed = 0
    
    for filepath in sorted(raw_files):
        total_processed += 1
        
        # Parse fields from the directory structure
        # Expected: RAW_DIR / tradition / subclass / filename
        relative = filepath.relative_to(RAW_DIR)
        parts = relative.parts
        
        if len(parts) < 3:
            # Skip stray files in root directories
            continue
            
        tradition = parts[0]
        subclass = parts[1]
        filename = parts[2]
        
        # Standardize labels
        standardized_genre = f"{tradition}_{subclass}"
        
        # Check 1: Empty file / Readability
        if filepath.stat().st_size == 0:
            cleaning_records.append({
                'path': str(filepath), 'status': 'removed', 'reason': 'corrupted (zero size)',
                'tradition': tradition, 'subclass': subclass, 'genre': standardized_genre
            })
            corrupt_empty_removed += 1
            continue
            
        try:
            y, sr = sf.read(str(filepath))
        except Exception as e:
            cleaning_records.append({
                'path': str(filepath), 'status': 'removed', 'reason': f'corrupted (read failure: {str(e)})',
                'tradition': tradition, 'subclass': subclass, 'genre': standardized_genre
            })
            corrupt_empty_removed += 1
            continue
            
        # Check 2: NaNs in audio content
        if np.isnan(y).any():
            cleaning_records.append({
                'path': str(filepath), 'status': 'removed', 'reason': 'corrupted (NaN values)',
                'tradition': tradition, 'subclass': subclass, 'genre': standardized_genre
            })
            corrupt_nan_removed += 1
            continue
            
        # Check 3: Check duplicates using MD5 checksum of audio samples
        file_hash = calculate_md5(str(filepath))
        if file_hash in seen_hashes:
            cleaning_records.append({
                'path': str(filepath), 'status': 'removed', 'reason': f'duplicate of {seen_hashes[file_hash]}',
                'tradition': tradition, 'subclass': subclass, 'genre': standardized_genre
            })
            duplicates_removed += 1
            continue
        seen_hashes[file_hash] = str(filepath)
        
        # Check 4: Inconsistent Duration (skip if less than 1.0 second)
        duration = len(y) / sr
        if duration < 1.0:
            cleaning_records.append({
                'path': str(filepath), 'status': 'removed', 'reason': f'inconsistent (too short: {duration:.2f}s)',
                'tradition': tradition, 'subclass': subclass, 'genre': standardized_genre
            })
            inconsistent_short_removed += 1
            continue
            
        # Standardize sample rate if needed
        # We write clean, standardized files to the CLEAN_DIR
        clean_class_dir = CLEAN_DIR / tradition / subclass
        clean_class_dir.mkdir(parents=True, exist_ok=True)
        clean_filepath = clean_class_dir / filename
        
        # Save standardized file
        if sr != SAMPLE_RATE:
            # Resample audio using librosa
            y_resampled = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)
            sf.write(clean_filepath, y_resampled, SAMPLE_RATE)
        else:
            sf.write(clean_filepath, y, SAMPLE_RATE)
            
        cleaning_records.append({
            'path': str(clean_filepath), 'status': 'clean', 'reason': 'passed validation',
            'tradition': tradition, 'subclass': subclass, 'genre': standardized_genre
        })
        
    df_cleaning = pd.DataFrame(cleaning_records)
    df_cleaning.to_csv(DATA_DIR / "cleaning_report.csv", index=False)
    
    # Save clean metadata
    df_clean = df_cleaning[df_cleaning['status'] == 'clean'].copy()
    df_clean.to_csv(DATA_DIR / "metadata_clean.csv", index=False)
    
    print("--- Data Cleaning Summary ---")
    print(f"Total processed files: {total_processed}")
    print(f"Duplicates removed: {duplicates_removed}")
    print(f"NaN corrupted files removed: {corrupt_nan_removed}")
    print(f"Empty/unreadable files removed: {corrupt_empty_removed}")
    print(f"Inconsistent files (too short) removed: {inconsistent_short_removed}")
    print(f"Clean files saved: {len(df_clean)}")
    print("-----------------------------")
    
    return df_clean, df_cleaning


# =====================================================================
# 3. Feature Engineering
# =====================================================================

def extract_features(df_clean):
    """Extract tabular statistical features and 2D Mel Spectrograms for each audio file."""
    print("\nExtracting acoustic features (Tabular & Spectrograms)...")
    
    tabular_features = []
    spectrograms = []
    labels = []
    meta_info = []
    
    genre_list = sorted(df_clean['genre'].unique())
    genre_to_idx = {g: i for i, g in enumerate(genre_list)}
    
    for idx, row in df_clean.iterrows():
        filepath = row['path']
        genre = row['genre']
        label_idx = genre_to_idx[genre]
        
        # Load standardized audio
        y, sr = sf.read(filepath)
        
        # 1. Padding/Cropping to exact length (just in case)
        if len(y) < NUM_SAMPLES:
            y = np.pad(y, (0, NUM_SAMPLES - len(y)))
        elif len(y) > NUM_SAMPLES:
            y = y[:NUM_SAMPLES]
            
        # 2. Extract Tabular Features (Statistical means and variances)
        # MFCC (20 coefficients)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        
        # Chroma STFT (12 bins)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=12)
        chroma_mean = np.mean(chroma, axis=1)
        chroma_std = np.std(chroma, axis=1)
        
        # Spectral Contrast (7 bands)
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_bands=6)
        contrast_mean = np.mean(contrast, axis=1)
        contrast_std = np.std(contrast, axis=1)
        
        # Spectral Centroid
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
        centroid_mean = np.mean(centroid)
        centroid_std = np.std(centroid)
        
        # Spectral Bandwidth
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        bandwidth_mean = np.mean(bandwidth)
        bandwidth_std = np.std(bandwidth)
        
        # Zero Crossing Rate
        zcr = librosa.feature.zero_crossing_rate(y)
        zcr_mean = np.mean(zcr)
        zcr_std = np.std(zcr)
        
        # Concatenate tabular features
        feat_vector = np.concatenate([
            mfcc_mean, mfcc_std,
            chroma_mean, chroma_std,
            contrast_mean, contrast_std,
            [centroid_mean, centroid_std],
            [bandwidth_mean, bandwidth_std],
            [zcr_mean, zcr_std]
        ])
        
        # 3. Extract 2D Mel Spectrogram
        melspec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, n_fft=2048, hop_length=512)
        log_melspec = librosa.power_to_db(melspec, ref=np.max)
        
        # Append lists
        tabular_features.append(feat_vector)
        spectrograms.append(log_melspec)
        labels.append(label_idx)
        meta_info.append(row.to_dict())
        
    X_tabular = np.array(tabular_features)
    X_spec = np.array(spectrograms)
    y_labels = np.array(labels)
    
    # Save feature matrices
    np.save(DATA_DIR / "X_tabular.npy", X_tabular)
    np.save(DATA_DIR / "X_spec.npy", X_spec)
    np.save(DATA_DIR / "y_labels.npy", y_labels)
    
    # Save feature names
    feature_names = (
        [f"mfcc_mean_{i}" for i in range(20)] + [f"mfcc_std_{i}" for i in range(20)] +
        [f"chroma_mean_{i}" for i in range(12)] + [f"chroma_std_{i}" for i in range(12)] +
        [f"contrast_mean_{i}" for i in range(7)] + [f"contrast_std_{i}" for i in range(7)] +
        ["centroid_mean", "centroid_std", "bandwidth_mean", "bandwidth_std", "zcr_mean", "zcr_std"]
    )
    
    print(f"Features extracted successfully!")
    print(f"Tabular feature matrix shape: {X_tabular.shape}")
    print(f"Spectrogram feature matrix shape: {X_spec.shape}")
    
    return X_tabular, X_spec, y_labels, feature_names, genre_list


# =====================================================================
# 4. Imbalance Remediation & Train-Val-Test Splitting
# =====================================================================

def split_and_balance(X_tab, X_sp, y, genres):
    """Splits dataset into stratified Train/Val/Test and applies oversampling to the Train split."""
    print("\nSplitting dataset and addressing class imbalance...")
    
    # Stratified Train/Val/Test split (70% Train, 15% Val, 15% Test)
    # First split: train vs valtest
    splitter1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, valtest_idx = next(splitter1.split(X_tab, y))
    
    X_tab_train, y_train = X_tab[train_idx], y[train_idx]
    X_sp_train = X_sp[train_idx]
    
    # Second split: val vs test
    y_valtest = y[valtest_idx]
    splitter2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_rel_idx, test_rel_idx = next(splitter2.split(valtest_idx, y_valtest))
    
    val_idx = valtest_idx[val_rel_idx]
    test_idx = valtest_idx[test_rel_idx]
    
    X_tab_val, X_sp_val, y_val = X_tab[val_idx], X_sp[val_idx], y[val_idx]
    X_tab_test, X_sp_test, y_test = X_tab[test_idx], X_sp[test_idx], y[test_idx]
    
    # --- Address Class Imbalance in Training Set ---
    # For Tabular models (RF, SVM), we perform Random Oversampling in Numpy
    class_counts = np.bincount(y_train)
    max_class_count = np.max(class_counts)
    
    oversampled_tab_idx = []
    for c in range(len(genres)):
        c_idx = np.where(y_train == c)[0]
        if len(c_idx) == 0:
            continue
        # Randomly choose elements with replacement to match max_class_count
        chosen = np.random.choice(c_idx, max_class_count, replace=True)
        oversampled_tab_idx.extend(chosen)
        
    oversampled_tab_idx = np.array(oversampled_tab_idx)
    np.random.shuffle(oversampled_tab_idx)
    
    X_tab_train_bal = X_tab_train[oversampled_tab_idx]
    y_train_bal = y_train[oversampled_tab_idx]
    
    print(f"Original training set size: {len(y_train)}")
    print(f"Oversampled training set size (Tabular): {len(y_train_bal)}")
    print(f"Validation set size: {len(y_val)}")
    print(f"Test set size: {len(y_test)}")
    
    # Scale tabular features
    scaler = StandardScaler()
    X_tab_train_bal_scaled = scaler.fit_transform(X_tab_train_bal)
    X_tab_val_scaled = scaler.transform(X_tab_val)
    X_tab_test_scaled = scaler.transform(X_tab_test)
    
    # For DL model, we'll compute class weights for cross-entropy loss instead of oversampling images
    total_train = len(y_train)
    num_classes = len(genres)
    class_weights = np.zeros(num_classes)
    for c in range(num_classes):
        count = class_counts[c] if c < len(class_counts) else 0
        if count > 0:
            class_weights[c] = total_train / (num_classes * count)
        else:
            class_weights[c] = 1.0
    class_weights = torch.tensor(class_weights, dtype=torch.float32)
    
    # Normalize spectrograms for the CNN model
    mean_spec = np.mean(X_sp_train)
    std_spec = np.std(X_sp_train) + 1e-6
    X_sp_train_norm = (X_sp - mean_spec) / std_spec  # Normalizing full dataset using train stats
    
    X_sp_train_split = X_sp_train_norm[train_idx]
    X_sp_val_split = X_sp_train_norm[val_idx]
    X_sp_test_split = X_sp_train_norm[test_idx]
    
    splits = {
        'tabular': {
            'train': X_tab_train_bal_scaled,
            'train_y': y_train_bal,
            'val': X_tab_val_scaled,
            'val_y': y_val,
            'test': X_tab_test_scaled,
            'test_y': y_test,
        },
        'spectrogram': {
            'train': X_sp_train_split,
            'train_y': y_train,
            'val': X_sp_val_split,
            'val_y': y_val,
            'test': X_sp_test_split,
            'test_y': y_test,
            'weights': class_weights
        }
    }
    
    return splits


# =====================================================================
# 5. Deep Learning Model & PyTorch Training
# =====================================================================

class MelSpectrogramCNN(nn.Module):
    """A 2D Convolutional Neural Network for Spectrogram-based Classification."""
    def __init__(self, num_classes):
        super(MelSpectrogramCNN, self).__init__()
        self.features = nn.Sequential(
            # Conv block 1
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Conv block 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Conv block 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # Conv block 4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x shape: (B, 1, H, W)
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

class SpectrogramDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1) # Add channel dim
        self.y = torch.tensor(y, dtype=torch.long)
        
    def __len__(self):
        return len(self.y)
        
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def train_cnn(splits, num_classes, epochs=25, lr=0.001, batch_size=16):
    """Trains the 2D CNN model on spectrograms."""
    print("\nTraining PyTorch 2D CNN on Mel Spectrograms...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    train_dataset = SpectrogramDataset(splits['spectrogram']['train'], splits['spectrogram']['train_y'])
    val_dataset = SpectrogramDataset(splits['spectrogram']['val'], splits['spectrogram']['val_y'])
    test_dataset = SpectrogramDataset(splits['spectrogram']['test'], splits['spectrogram']['test_y'])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    model = MelSpectrogramCNN(num_classes).to(device)
    
    # Class weights for CrossEntropyLoss to handle imbalance
    weights = splits['spectrogram']['weights'].to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_val_loss = float('inf')
    best_model_path = RESULTS_DIR / "best_cnn.pt"
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        total_train = 0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            train_correct += predicted.eq(targets).sum().item()
            total_train += targets.size(0)
            
        scheduler.step()
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        total_val = 0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                val_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(targets).sum().item()
                total_val += targets.size(0)
                
        epoch_train_loss = train_loss / total_train
        epoch_train_acc = train_correct / total_train
        epoch_val_loss = val_loss / total_val
        epoch_val_acc = val_correct / total_val
        
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)
        
        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == epochs - 1:
            print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc:.4f} | Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.4f}")
            
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), best_model_path)
            
    # Load best model for evaluation
    model.load_state_dict(torch.load(best_model_path))
    model.eval()
    
    test_preds = []
    test_probs = []
    test_targets = []
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            test_preds.extend(predicted.cpu().numpy())
            test_probs.extend(probs.cpu().numpy())
            test_targets.extend(targets.cpu().numpy())
            
    return np.array(test_preds), np.array(test_probs), np.array(test_targets), history


# =====================================================================
# 6. Evaluation, Visualization, and Comparison
# =====================================================================

def evaluate_and_compare(splits, genres):
    """Trains classical ML models, gets DL predictions, evaluates and visualizes everything."""
    # 1. Train and evaluate Random Forest
    print("\nTraining and evaluating Random Forest Classifier...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    rf.fit(splits['tabular']['train'], splits['tabular']['train_y'])
    
    rf_preds = rf.predict(splits['tabular']['test'])
    rf_probs = rf.predict_proba(splits['tabular']['test'])
    
    # 2. Train and evaluate SVM
    print("Training and evaluating Support Vector Machine (SVM) Classifier...")
    svm = SVC(kernel='rbf', C=10.0, probability=True, random_state=42, class_weight='balanced')
    svm.fit(splits['tabular']['train'], splits['tabular']['train_y'])
    
    svm_preds = svm.predict(splits['tabular']['test'])
    svm_probs = svm.predict_proba(splits['tabular']['test'])
    
    # 3. Train and evaluate PyTorch CNN
    num_classes = len(genres)
    cnn_preds, cnn_probs, cnn_targets, cnn_history = train_cnn(splits, num_classes, epochs=25)
    
    # Verify targets match
    test_y = splits['tabular']['test_y']
    assert np.array_equal(test_y, cnn_targets), "Target labels across splits do not match!"
    
    # --- Compute Metrics ---
    models = {
        'Random Forest (Tabular)': (rf_preds, rf_probs),
        'Support Vector Machine (Tabular)': (svm_preds, svm_probs),
        '2D CNN (Spectrogram)': (cnn_preds, cnn_probs)
    }
    
    comparison_data = []
    confusion_matrices = {}
    reports = {}
    
    for name, (preds, probs) in models.items():
        acc = accuracy_score(test_y, preds)
        prec, rec, f1, _ = precision_recall_fscore_support(test_y, preds, average='macro', zero_division=0)
        prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(test_y, preds, average='weighted', zero_division=0)
        
        comparison_data.append({
            'Model': name,
            'Accuracy': acc,
            'F1-Score (Macro)': f1,
            'Precision (Macro)': prec,
            'Recall (Macro)': rec,
            'F1-Score (Weighted)': f1_w
        })
        
        confusion_matrices[name] = confusion_matrix(test_y, preds)
        reports[name] = classification_report(test_y, preds, target_names=genres, zero_division=0)
        
    df_compare = pd.DataFrame(comparison_data)
    df_compare.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    
    print("\n" + "="*60)
    print("  MODEL COMPARISON REPORT")
    print("="*60)
    print(df_compare.to_string(index=False))
    print("="*60 + "\n")
    
    # --- Visualizations ---
    print("Generating evaluation plots...")
    
    # Plot 1: Class Distribution before and after data cleaning
    df_clean = pd.read_csv(DATA_DIR / "metadata_clean.csv")
    df_raw = pd.read_csv(DATA_DIR / "cleaning_report.csv")
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=False)
    
    raw_counts = df_raw['genre'].value_counts()
    clean_counts = df_clean['genre'].value_counts()
    
    # Sort genres for consistency
    all_genres = sorted(list(set(raw_counts.index).union(set(clean_counts.index))))
    raw_vals = [raw_counts.get(g, 0) for g in all_genres]
    clean_vals = [clean_counts.get(g, 0) for g in all_genres]
    
    sns.barplot(x=raw_vals, y=all_genres, ax=axes[0], palette="flare")
    axes[0].set_title("Raw Class Distribution (Before Cleaning)")
    axes[0].set_xlabel("Number of Samples")
    
    sns.barplot(x=clean_vals, y=all_genres, ax=axes[1], palette="crest")
    axes[1].set_title("Clean Class Distribution (After Cleaning)")
    axes[1].set_xlabel("Number of Samples")
    
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "class_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Plot 2: CNN Training history
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(cnn_history['train_loss'], label='Train Loss', color='darkblue', linewidth=2)
    axes[0].plot(cnn_history['val_loss'], label='Val Loss', color='orange', linewidth=2, linestyle='--')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('CNN Loss Curves')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(cnn_history['train_acc'], label='Train Accuracy', color='darkblue', linewidth=2)
    axes[1].plot(cnn_history['val_acc'], label='Val Accuracy', color='orange', linewidth=2, linestyle='--')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('CNN Accuracy Curves')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "cnn_training_history.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Plot 3: Confusion Matrices for all three models
    for name, cm in confusion_matrices.items():
        plt.figure(figsize=(10, 8))
        # Normalize
        cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)
        sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                    xticklabels=genres, yticklabels=genres, cbar=True)
        plt.title(f"Confusion Matrix: {name}")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.tight_layout()
        
        # Create safe filename
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        plt.savefig(RESULTS_DIR / f"confusion_matrix_{safe_name}.png", dpi=150, bbox_inches='tight')
        plt.close()
        
    print(f"All plots saved to {RESULTS_DIR.resolve()}/")
    
    return df_compare, reports, df_raw


# =====================================================================
# 7. Generate Text / Markdown Report
# =====================================================================

def generate_report(df_compare, reports, df_raw, df_clean, genres):
    """Generate a markdown report and save it to the output directory."""
    print("Writing markdown report...")
    
    report_path = RESULTS_DIR / "pipeline_report.md"
    
    # Calculate dataset stats
    total_raw = len(df_raw)
    total_clean = len(df_clean)
    removed = total_raw - total_clean
    
    raw_by_tradition = df_raw.groupby('tradition').size().to_dict() if 'tradition' in df_raw.columns else {}
    clean_by_tradition = df_clean.groupby('tradition').size().to_dict() if 'tradition' in df_clean.columns else {}
    
    # Build markdown content
    md = []
    md.append("# Unified Music Genre Classification Report (Non-Western Traditions)")
    md.append(f"**Generated on**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    md.append("## 1. Unified Dataset Summary")
    md.append("The unified music dataset compiles tracks across three microtonal non-Western traditions:")
    md.append("1. **Turkish Makam** (53-comma tuning system)")
    md.append("2. **Saraga Hindustani** (22-sruti North Indian Classical system)")
    md.append("3. **Saraga Carnatic** (22-sruti South Indian Classical system)\n")
    
    md.append("| Tradition | Raw Samples | Clean Samples | Standardized Classes |")
    md.append("|-----------|-------------|---------------|----------------------|")
    for trad in ['turkish_makam', 'saraga_hindustani', 'saraga_carnatic']:
        raw_cnt = raw_by_tradition.get(trad, 0)
        clean_cnt = clean_by_tradition.get(trad, 0)
        classes = [g.split('_')[1] for g in genres if g.startswith(trad)]
        md.append(f"| {trad.replace('_', ' ').title()} | {raw_cnt} | {clean_cnt} | {', '.join(classes)} |")
    md.append(f"| **Total** | **{total_raw}** | **{total_clean}** | **{len(genres)} subclasses** |\n")
    
    md.append("## 2. Data Cleaning and Standardization Report")
    md.append("The dataset underwent a multi-stage validation check to resolve corrupted and duplicate records:")
    md.append("- **Duplicate Removal**: Scanned MD5 file-checksums of audio signals to prune redundant files.")
    md.append("- **Corruption Filtering**: Checked files for empty size, read errors via `soundfile`, or missing/NaN signal arrays.")
    md.append("- **Inconsistency Control**: Filtered out files shorter than 1.0 second and standardized all sample rates to 22,050 Hz via librosa resampling.\n")
    
    md.append("### Filtering Statistics")
    # Get cleaning reasons count
    reasons = df_raw[df_raw['status'] == 'removed']['reason'].value_counts()
    md.append("| Reason for Removal | Count |")
    md.append("|--------------------|-------|")
    for reason, cnt in reasons.items():
        md.append(f"| {reason} | {cnt} |")
    md.append(f"| **Total Removed** | **{removed}** |\n")
    
    md.append("## 3. Genre Mapping Hierarchy")
    md.append("To respect the specific modal hierarchies, the unified label combines the tradition and the subclass/mode:")
    md.append("| Standardized Label | Tradition | Local Subclass/Mode |")
    md.append("|--------------------|-----------|---------------------|")
    for g in genres:
        trad = 'turkish_makam' if 'turkish_makam' in g else ('saraga_hindustani' if 'hindustani' in g else 'saraga_carnatic')
        sub = g.replace(f"{trad}_", "")
        md.append(f"| `{g}` | {trad.replace('_', ' ').title()} | {sub} |")
    md.append("\n")
    
    md.append("## 4. Feature Engineering Details")
    md.append("For each audio file, we extract two representations:")
    md.append("1. **Tabular Acoustic Features** (84 dimensions):")
    md.append("   - **MFCCs** (20 coefficients): Mean and standard deviation across time (40 features).")
    md.append("   - **Chroma STFT** (12 pitch bins): Mean and standard deviation representing pitch class profiles (24 features).")
    md.append("   - **Spectral Contrast** (7 frequency sub-bands): Mean and standard deviation measuring spectral peak-valley structure (14 features).")
    md.append("   - **Global Spectral Statistics**: Spectral Centroid, Bandwidth, and Zero Crossing Rate (6 features).")
    md.append("2. **2D Mel Spectrograms**: Shape (128, 130), capturing joint time-frequency energy contours for deep learning backbone inputs.\n")
    
    md.append("## 5. Model Comparison and Evaluation")
    md.append("We evaluated three architectures on a 15% stratified test set. To resolve the class imbalance (caused by the higher sample density of Turkish Makam compared to Indian traditions), we used:")
    md.append("- **Tabular Models**: Random oversampling on the training split.")
    md.append("- **PyTorch CNN**: Class-weighted categorical cross-entropy loss.\n")
    
    md.append("### Results Table")
    md.append("| Model | Accuracy | F1 (Macro) | Precision (Macro) | Recall (Macro) | F1 (Weighted) |")
    md.append("|-------|----------|------------|-------------------|----------------|---------------|")
    for _, row in df_compare.iterrows():
        md.append(f"| {row['Model']} | {row['Accuracy']:.4f} | {row['F1-Score (Macro)']:.4f} | {row['Precision (Macro)']:.4f} | {row['Recall (Macro)']:.4f} | {row['F1-Score (Weighted)']:.4f} |")
    md.append("\n")
    
    md.append("### Per-Class Performance Reports")
    for name, rep in reports.items():
        md.append(f"#### {name}")
        md.append("```")
        md.append(rep)
        md.append("```\n")
        
    md.append("## 6. Recommendations & Quality Control")
    md.append("1. **Adaptive Spectral Warping**: Because Western Mel spectrograms warp frequencies logarithmically (tuned for equal temperament), they blur microtonal distinctions (e.g. 53-comma Turkish makams or 22 srutis). Integrating a learnable **Adaptive Frequency Warping** layer (like Toggle 1 in the main codebase) will yield significant classification gains.")
    md.append("2. **Augmentation**: Non-Western recordings are often live and contain room reverberation. Augmenting training waveforms with room impulse responses (RIR) and noise injection will make the classifiers more robust.")
    md.append("3. **Hierarchical Routing**: Train a hierarchical model that first classifies the tradition (Makam vs Hindustani vs Carnatic) and then uses specialized sub-classifiers to identify the specific mode. This reflects the musical hierarchy and restricts the search space.")
    
    with open(report_path, 'w') as f:
        f.write("\n".join(md))
        
    print(f"Report saved to {report_path.resolve()}")


# =====================================================================
# Main Execution Flow
# =====================================================================

def main():
    print(f"=== Unified Music Classification Pipeline Starting ===")
    
    # Step 1: Generate Mock Datasets
    generate_dataset()
    
    # Step 2: Clean and Standardize Data
    df_clean, df_raw = clean_and_standardize()
    
    # Step 3: Feature Extraction
    X_tab, X_sp, y, feat_names, genres = extract_features(df_clean)
    
    # Step 4: Stratification and Balancing
    splits = split_and_balance(X_tab, X_sp, y, genres)
    
    # Step 5 & 6: Train, Evaluate, and Compare
    df_compare, reports, df_raw = evaluate_and_compare(splits, genres)
    
    # Step 7: Write Markdown Report
    generate_report(df_compare, reports, df_raw, df_clean, genres)
    
    print("\n=== Unified Music Classification Pipeline Completed Successfully! ===")

if __name__ == '__main__':
    main()
