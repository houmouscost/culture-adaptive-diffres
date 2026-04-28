"""
Dataset loaders for multi-tradition music classification.
==========================================================
Handles:
  - GTZAN:           10 genres x 100 clips x 30s @ 22050 Hz (Western)
  - Turkish Makam:   ~20 makam classes, ~1000 recordings (microtonal, 53-comma)
  - Saraga:          Hindustani + Carnatic raga classification (microtonal)
  - Custom:          any folder-structured audio dataset (genre/filename.wav)
  - Multi-dataset:   combined training across traditions for cross-cultural eval

Turkish Makam and Saraga are loaded via `mirdata` when available, falling back
to direct folder-based loading. The key hypothesis: adaptive frequency warping
shows larger improvements on non-Western datasets where tuning systems misalign
with Western mel spectrogram bins.
"""

import os
import json
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset, DataLoader, Subset, ConcatDataset
from sklearn.model_selection import StratifiedShuffleSplit


# ── Dataset Registry ────────────────────────────────────────────────────────

GTZAN_GENRES = [
    'blues', 'classical', 'country', 'disco', 'hiphop',
    'jazz', 'metal', 'pop', 'reggae', 'rock'
]

# Turkish Makam: top-20 most frequent makams in CompMusic corpus
TURKISH_MAKAM_GENRES = [
    'hicaz', 'nihavent', 'kurdi', 'rast', 'huseyni',
    'ussak', 'segah', 'huzzam', 'mahur', 'karcigar',
    'suzinak', 'bayati', 'saba', 'muhayyer', 'acemasir',
    'buselik', 'evic', 'neva', 'tahir', 'kurdilihicazki'
]

# Saraga: top-10 Hindustani ragas (commonly used subset)
SARAGA_HINDUSTANI_GENRES = [
    'bhairavi', 'bageshri', 'darbar', 'malkauns', 'tilak_kamod',
    'yaman', 'bhoopali', 'jaijaivanti', 'alhaiya_bilawal', 'bhimpalasi'
]

# Saraga: top-10 Carnatic ragas
SARAGA_CARNATIC_GENRES = [
    'sankarabharanam', 'kalyani', 'todi', 'begada', 'saveri',
    'sahana', 'varali', 'panchu', 'anandabhairavi', 'mohana'
]

DATASET_REGISTRY = {
    'gtzan': {
        'genres': GTZAN_GENRES,
        'num_classes': 10,
        'root_key': 'root',
        'description': 'GTZAN: 10 Western genres, 1000 clips',
        'tradition': 'western',
    },
    'turkish_makam': {
        'genres': TURKISH_MAKAM_GENRES,
        'num_classes': 20,
        'root_key': 'turkish_makam_root',
        'description': 'Turkish Makam: ~20 makams, ~1000 recordings (53-comma microtonal)',
        'tradition': 'non-western',
    },
    'saraga_hindustani': {
        'genres': SARAGA_HINDUSTANI_GENRES,
        'num_classes': 10,
        'root_key': 'saraga_hindustani_root',
        'description': 'Saraga Hindustani: ~10 ragas, ~100 recordings (22 sruti microtonal)',
        'tradition': 'non-western',
    },
    'saraga_carnatic': {
        'genres': SARAGA_CARNATIC_GENRES,
        'num_classes': 10,
        'root_key': 'saraga_carnatic_root',
        'description': 'Saraga Carnatic: ~10 ragas, ~70-250 recordings (22 sruti microtonal)',
        'tradition': 'non-western',
    },
}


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
    tradition : str
        'western' or 'non-western' — for tracking in multi-dataset setups.
    """

    def __init__(
        self,
        root: str,
        sample_rate: int = 22050,
        duration: float = 30.0,
        genres: Optional[list[str]] = None,
        transform=None,
        tradition: str = 'western',
    ):
        self.root = Path(root)
        self.sample_rate = sample_rate
        self.duration = duration
        self.num_samples = int(sample_rate * duration)
        self.transform = transform
        self.tradition = tradition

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
              f"across {self.num_classes} genres from {self.root} "
              f"(tradition: {self.tradition})")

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


class TurkishMakamDataset(AudioDataset):
    """Turkish Makam dataset loader with mirdata fallback.

    If the data is already prepared in folder structure (makam_name/files.mp3),
    uses the base AudioDataset. Otherwise, uses mirdata to download and prepare.
    """

    def __init__(
        self,
        root: str,
        sample_rate: int = 22050,
        duration: float = 30.0,
        genres: Optional[list[str]] = None,
        transform=None,
        max_makams: int = 20,
    ):
        # Try folder-based first; if not found, try mirdata
        root_path = Path(root)
        if not root_path.exists() or not any(root_path.iterdir()):
            print(f"[TurkishMakam] Folder {root} not found. "
                  f"Run: python scripts/download_datasets.py --turkish_makam")
            print(f"[TurkishMakam] Or install mirdata (pip install mirdata) "
                  f"and use mirdata.initialize('turkish_makam').download()")

        super().__init__(
            root=root,
            sample_rate=sample_rate,
            duration=duration,
            genres=genres or TURKISH_MAKAM_GENRES[:max_makams],
            transform=transform,
            tradition='non-western',
        )


class SaragaDataset(AudioDataset):
    """Saraga (Hindustani or Carnatic) raga classification dataset."""

    def __init__(
        self,
        root: str,
        tradition: str = 'hindustani',
        sample_rate: int = 22050,
        duration: float = 30.0,
        genres: Optional[list[str]] = None,
        transform=None,
    ):
        root_path = Path(root)
        if not root_path.exists() or not any(root_path.iterdir()):
            print(f"[Saraga] Folder {root} not found. "
                  f"Run: python scripts/download_datasets.py --saraga_{tradition}")

        default_genres = (SARAGA_HINDUSTANI_GENRES if tradition == 'hindustani'
                          else SARAGA_CARNATIC_GENRES)

        super().__init__(
            root=root,
            sample_rate=sample_rate,
            duration=duration,
            genres=genres or default_genres,
            transform=transform,
            tradition='non-western',
        )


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
        # Our spec is (B, 1, T, F) -> transpose to (B, 1, F, T)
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


def _create_dataset_for_name(
    name: str,
    cfg: dict,
    audio_cfg: dict,
    transform=None,
) -> AudioDataset:
    """Create the appropriate dataset based on the dataset name."""
    if name not in DATASET_REGISTRY:
        raise ValueError(
            f"Unknown dataset '{name}'. Choose from: {list(DATASET_REGISTRY.keys())} + 'custom'"
        )

    info = DATASET_REGISTRY[name]
    root = cfg['dataset'].get(info['root_key'], cfg['dataset'].get('root', './data'))

    kwargs = dict(
        root=root,
        sample_rate=audio_cfg['sample_rate'],
        duration=audio_cfg['duration'],
        genres=info['genres'],
        transform=transform,
        tradition=info['tradition'],
    )

    if name == 'turkish_makam':
        return TurkishMakamDataset(
            root=root,
            sample_rate=audio_cfg['sample_rate'],
            duration=audio_cfg['duration'],
            genres=info['genres'],
            transform=transform,
        )
    elif name in ('saraga_hindustani', 'saraga_carnatic'):
        tradition = 'hindustani' if 'hindustani' in name else 'carnatic'
        return SaragaDataset(
            root=root,
            tradition=tradition,
            sample_rate=audio_cfg['sample_rate'],
            duration=audio_cfg['duration'],
            genres=info['genres'],
            transform=transform,
        )
    else:
        return AudioDataset(**kwargs)


def build_dataloaders(
    cfg: dict,
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """Build train/val/test dataloaders from config.

    Supports single dataset or multi-dataset training.
    For multi-dataset: concatenates datasets with PER-DATASET label spaces
    (i.e., separate classification heads are NOT merged — each dataset
    trains independently in sequence, or you use the same model with
    num_classes set to the target dataset).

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

    dataset_name = ds_cfg['name']

    # ── Multi-dataset mode ──
    if dataset_name == 'multi':
        dataset_names = ds_cfg.get('datasets', ['gtzan'])
        print(f"[Data] Multi-dataset mode: {dataset_names}")

        # Use the FIRST dataset as primary (defines label space)
        primary_name = dataset_names[0]
        primary_info = DATASET_REGISTRY.get(primary_name, {})
        genres = primary_info.get('genres', GTZAN_GENRES)
        root = ds_cfg.get(primary_info.get('root_key', 'root'), ds_cfg.get('root', './data'))

        # Train augmentation
        train_aug = WaveformAugmentation(
            noise_snr_range=tuple(aug_cfg['noise_snr_db']),
            time_stretch_range=tuple(aug_cfg['time_stretch']),
        )

        # Create datasets for each tradition and concatenate
        # NOTE: multi-dataset training uses the primary dataset's label space
        # For cross-dataset evaluation, train on each separately
        full_dataset = _create_dataset_for_name(
            primary_name, cfg, audio_cfg, transform=None
        )
        genre_names = full_dataset.genres

        cfg['classifier']['num_classes'] = full_dataset.num_classes
    else:
        # ── Single dataset mode ──
        if dataset_name == 'custom':
            genres = None  # auto-discover
            root = ds_cfg['custom_root']
        elif dataset_name in DATASET_REGISTRY:
            info = DATASET_REGISTRY[dataset_name]
            genres = info['genres']
            root = ds_cfg.get(info['root_key'], ds_cfg.get('root', './data'))
        else:
            raise ValueError(
                f"Unknown dataset '{dataset_name}'. "
                f"Choose from: {list(DATASET_REGISTRY.keys())} + 'custom' + 'multi'"
            )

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
            transform=None,
        )
        genre_names = full_dataset.genres

        # Override num_classes in config
        if ds_cfg.get('custom_num_classes'):
            cfg['classifier']['num_classes'] = ds_cfg['custom_num_classes']
        elif dataset_name in DATASET_REGISTRY:
            cfg['classifier']['num_classes'] = DATASET_REGISTRY[dataset_name]['num_classes']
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
    if dataset_name == 'multi':
        train_dataset = _create_dataset_for_name(
            ds_cfg.get('datasets', ['gtzan'])[0], cfg, audio_cfg, transform=train_aug
        )
        eval_dataset = _create_dataset_for_name(
            ds_cfg.get('datasets', ['gtzan'])[0], cfg, audio_cfg, transform=None
        )
    elif dataset_name == 'turkish_makam':
        train_dataset = TurkishMakamDataset(
            root=root,
            sample_rate=audio_cfg['sample_rate'],
            duration=audio_cfg['duration'],
            genres=genre_names,
            transform=train_aug,
        )
        eval_dataset = TurkishMakamDataset(
            root=root,
            sample_rate=audio_cfg['sample_rate'],
            duration=audio_cfg['duration'],
            genres=genre_names,
            transform=None,
        )
    elif dataset_name in ('saraga_hindustani', 'saraga_carnatic'):
        tradition = 'hindustani' if 'hindustani' in dataset_name else 'carnatic'
        train_dataset = SaragaDataset(
            root=root, tradition=tradition,
            sample_rate=audio_cfg['sample_rate'],
            duration=audio_cfg['duration'],
            genres=genre_names, transform=train_aug,
        )
        eval_dataset = SaragaDataset(
            root=root, tradition=tradition,
            sample_rate=audio_cfg['sample_rate'],
            duration=audio_cfg['duration'],
            genres=genre_names, transform=None,
        )
    else:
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

    tradition_info = ""
    if dataset_name in DATASET_REGISTRY:
        tradition_info = f", Tradition: {DATASET_REGISTRY[dataset_name]['tradition']}"
    print(f"[Data] Train: {len(train_subset)}, Val: {len(val_subset)}, "
          f"Test: {len(test_subset)}, Classes: {len(genre_names)}{tradition_info}")

    return train_loader, val_loader, test_loader, genre_names


import torch.nn.functional as F  # noqa: E402 (needed for Mixup)
