"""
Dataset loaders for GTZAN and custom datasets.
===============================================
Handles:
  - GTZAN: 10 genres × 100 clips × 30s @ 22050 Hz
  - Custom: any folder-structured audio dataset (genre/filename.wav)
  - Train/val/test stratified splitting
  - On-the-fly audio loading and resampling
"""

import os
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import StratifiedShuffleSplit


# ── Genre mappings ──────────────────────────────────────────────────────────

GTZAN_GENRES = [
    'blues', 'classical', 'country', 'disco', 'hiphop',
    'jazz', 'metal', 'pop', 'reggae', 'rock'
]


class AudioDataset(Dataset):
    """General-purpose audio classification dataset.

    Expects folder structure:
        root/
          genre_a/
            001.wav
            002.wav
          genre_b/
            ...

    Parameters
    ----------
    root : str
        Root directory of the dataset.
    sample_rate : int
        Target sample rate (will resample if needed).
    duration : float
        Target duration in seconds (will pad/crop).
    genres : list[str] | None
        Explicit genre list. If None, inferred from subfolder names (sorted).
    transform : callable | None
        Optional waveform augmentation (applied after loading).
    """

    def __init__(
        self,
        root: str,
        sample_rate: int = 22050,
        duration: float = 30.0,
        genres: Optional[list[str]] = None,
        transform=None,
    ):
        self.root = Path(root)
        self.sample_rate = sample_rate
        self.duration = duration
        self.num_samples = int(sample_rate * duration)
        self.transform = transform

        # Discover genres and files
        if genres is not None:
            self.genres = sorted(genres)
        else:
            self.genres = sorted([
                d.name for d in self.root.iterdir()
                if d.is_dir() and not d.name.startswith('.')
            ])

        self.genre_to_idx = {g: i for i, g in enumerate(self.genres)}
        self.num_classes = len(self.genres)

        self.samples = []  # list of (filepath, label_idx)
        for genre in self.genres:
            genre_dir = self.root / genre
            if not genre_dir.exists():
                continue
            for audio_file in sorted(genre_dir.iterdir()):
                if audio_file.suffix.lower() in {'.wav', '.mp3', '.flac', '.ogg', '.au'}:
                    self.samples.append(
                        (str(audio_file), self.genre_to_idx[genre])
                    )

        print(f"[AudioDataset] Loaded {len(self.samples)} samples "
              f"across {self.num_classes} genres from {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        filepath, label = self.samples[idx]

        try:
            waveform, sr = torchaudio.load(filepath)
        except Exception as e:
            print(f"[Warning] Failed to load {filepath}: {e}")
            # Return silence
            return torch.zeros(1, self.num_samples), label

        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample if needed
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)

        # Pad or crop to target length
        if waveform.shape[1] < self.num_samples:
            pad_amount = self.num_samples - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, pad_amount))
        elif waveform.shape[1] > self.num_samples:
            # Random crop during training, center crop during eval
            if self.transform is not None:
                start = random.randint(0, waveform.shape[1] - self.num_samples)
            else:
                start = (waveform.shape[1] - self.num_samples) // 2
            waveform = waveform[:, start:start + self.num_samples]

        # Normalize to [-1, 1]
        peak = waveform.abs().max()
        if peak > 0:
            waveform = waveform / peak

        # Apply augmentation
        if self.transform is not None:
            waveform = self.transform(waveform)

        return waveform.squeeze(0), label  # (num_samples,), label

    def get_labels(self) -> list[int]:
        """Return all labels for stratified splitting."""
        return [label for _, label in self.samples]


# ── Data Augmentation ───────────────────────────────────────────────────────

class WaveformAugmentation:
    """Waveform-level augmentation pipeline.

    Parameters
    ----------
    noise_snr_range : tuple[float, float]
        SNR range (dB) for additive Gaussian noise.
    time_stretch_range : tuple[float, float]
        Range for time stretching factor.
    """

    def __init__(
        self,
        noise_snr_range: tuple[float, float] = (5, 30),
        time_stretch_range: tuple[float, float] = (0.9, 1.1),
        p_noise: float = 0.5,
        p_gain: float = 0.3,
    ):
        self.noise_snr_range = noise_snr_range
        self.time_stretch_range = time_stretch_range
        self.p_noise = p_noise
        self.p_gain = p_gain

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        # Additive noise
        if random.random() < self.p_noise:
            snr_db = random.uniform(*self.noise_snr_range)
            signal_power = waveform.pow(2).mean()
            noise_power = signal_power / (10 ** (snr_db / 10))
            noise = torch.randn_like(waveform) * noise_power.sqrt()
            waveform = waveform + noise

        # Random gain
        if random.random() < self.p_gain:
            gain_db = random.uniform(-6, 6)
            waveform = waveform * (10 ** (gain_db / 20))

        return waveform


class SpecAugment:
    """SpecAugment applied to mel spectrograms (inside the model forward).

    This is a separate module used inside the training loop, NOT in the
    dataset. It applies time/frequency masking to spectrograms.
    """

    def __init__(
        self,
        time_mask_max: int = 40,
        freq_mask_max: int = 20,
        n_time_masks: int = 2,
        n_freq_masks: int = 2,
    ):
        self.time_masking = torchaudio.transforms.TimeMasking(
            time_mask_param=time_mask_max
        )
        self.freq_masking = torchaudio.transforms.FrequencyMasking(
            freq_mask_param=freq_mask_max
        )
        self.n_time = n_time_masks
        self.n_freq = n_freq_masks

    def __call__(self, spec: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        spec : (B, 1, T, F) spectrogram

        Returns
        -------
        masked : (B, 1, T, F) spectrogram with masks applied
        """
        # torchaudio expects (B, n_mels, time) for masking
        # Our spec is (B, 1, T, F) → transpose to (B, 1, F, T)
        spec = spec.transpose(2, 3)
        for _ in range(self.n_freq):
            spec = self.freq_masking(spec)
        for _ in range(self.n_time):
            spec = self.time_masking(spec)
        return spec.transpose(2, 3)


# ── Splitting & DataLoader creation ────────────────────────────────────────

class Mixup:
    """Mixup data augmentation (Zhang et al., 2018).

    Applied at the batch level during training.
    """

    def __init__(self, alpha: float = 0.3):
        self.alpha = alpha

    def __call__(
        self, x: torch.Tensor, y: torch.Tensor, num_classes: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x : (B, ...) input batch
        y : (B,) integer labels

        Returns
        -------
        x_mixed : (B, ...) mixed inputs
        y_mixed : (B, num_classes) soft label targets
        """
        if self.alpha <= 0:
            y_onehot = F.one_hot(y, num_classes).float()
            return x, y_onehot

        lam = np.random.beta(self.alpha, self.alpha)
        batch_size = x.shape[0]
        index = torch.randperm(batch_size, device=x.device)

        x_mixed = lam * x + (1 - lam) * x[index]
        y_onehot = F.one_hot(y, num_classes).float()
        y_mixed = lam * y_onehot + (1 - lam) * y_onehot[index]

        return x_mixed, y_mixed


def build_dataloaders(
    cfg: dict,
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """Build train/val/test dataloaders from config.

    Parameters
    ----------
    cfg : dict
        Full config dict.

    Returns
    -------
    train_loader, val_loader, test_loader, genre_names
    """
    ds_cfg = cfg['dataset']
    audio_cfg = cfg['audio']
    aug_cfg = cfg['augmentation']

    # Build dataset
    if ds_cfg['name'] == 'gtzan':
        genres = GTZAN_GENRES
        root = ds_cfg['root']
    else:
        genres = None  # auto-discover
        root = ds_cfg['custom_root']

    # Train augmentation
    train_aug = WaveformAugmentation(
        noise_snr_range=tuple(aug_cfg['noise_snr_db']),
        time_stretch_range=tuple(aug_cfg['time_stretch']),
    )

    full_dataset = AudioDataset(
        root=root,
        sample_rate=audio_cfg['sample_rate'],
        duration=audio_cfg['duration'],
        genres=genres,
        transform=None,  # augmentation applied separately per split
    )
    genre_names = full_dataset.genres

    # Override num_classes in config if needed
    if ds_cfg.get('custom_num_classes'):
        cfg['classifier']['num_classes'] = ds_cfg['custom_num_classes']
    elif ds_cfg['name'] == 'gtzan':
        cfg['classifier']['num_classes'] = 10
    else:
        cfg['classifier']['num_classes'] = full_dataset.num_classes

    # Stratified train/val/test split
    labels = full_dataset.get_labels()
    ratios = ds_cfg['split_ratio']
    seed = ds_cfg['seed']

    # First split: train vs (val+test)
    splitter1 = StratifiedShuffleSplit(
        n_splits=1, test_size=ratios[1] + ratios[2], random_state=seed
    )
    train_idx, valtest_idx = next(splitter1.split(range(len(labels)), labels))

    # Second split: val vs test
    valtest_labels = [labels[i] for i in valtest_idx]
    test_ratio = ratios[2] / (ratios[1] + ratios[2])
    splitter2 = StratifiedShuffleSplit(
        n_splits=1, test_size=test_ratio, random_state=seed
    )
    relative_val_idx, relative_test_idx = next(
        splitter2.split(range(len(valtest_idx)), valtest_labels)
    )
    val_idx = valtest_idx[relative_val_idx]
    test_idx = valtest_idx[relative_test_idx]

    # Create split datasets with appropriate transforms
    train_dataset = AudioDataset(
        root=root,
        sample_rate=audio_cfg['sample_rate'],
        duration=audio_cfg['duration'],
        genres=genre_names,
        transform=train_aug,
    )
    eval_dataset = AudioDataset(
        root=root,
        sample_rate=audio_cfg['sample_rate'],
        duration=audio_cfg['duration'],
        genres=genre_names,
        transform=None,
    )

    train_subset = Subset(train_dataset, train_idx)
    val_subset = Subset(eval_dataset, val_idx)
    test_subset = Subset(eval_dataset, test_idx)

    bs = cfg['training']['batch_size']
    nw = ds_cfg['num_workers']

    train_loader = DataLoader(
        train_subset, batch_size=bs, shuffle=True,
        num_workers=nw, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_subset, batch_size=bs, shuffle=False,
        num_workers=nw, pin_memory=True,
    )
    test_loader = DataLoader(
        test_subset, batch_size=bs, shuffle=False,
        num_workers=nw, pin_memory=True,
    )

    print(f"[Data] Train: {len(train_subset)}, Val: {len(val_subset)}, "
          f"Test: {len(test_subset)}, Classes: {len(genre_names)}")

    return train_loader, val_loader, test_loader, genre_names


import torch.nn.functional as F  # noqa: E402 (needed for Mixup)
