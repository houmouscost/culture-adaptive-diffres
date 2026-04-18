"""
Visualization utilities for Paper 1 analysis.
===============================================
Produces publication-quality figures for:
  1. DiffRes learned temporal resolution maps
  2. Culture-Adaptive frequency warping curves
  3. Confusion matrices (per-genre)
  4. t-SNE of learned embeddings colored by genre
  5. Ablation comparison charts
"""

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.manifold import TSNE


def plot_diffres_scores(
    scores: np.ndarray,
    save_path: str,
    title: str = "DiffRes Learned Temporal Resolution",
):
    """Plot the temporal importance scores learned by DiffRes.

    Parameters
    ----------
    scores : (T,) importance scores for one sample
    save_path : str
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 5), gridspec_kw={'height_ratios': [3, 1]})

    # Top: score magnitude
    axes[0].fill_between(range(len(scores)), scores, alpha=0.7, color='#2196F3')
    axes[0].set_ylabel('Importance Score')
    axes[0].set_title(title)
    axes[0].set_xlim(0, len(scores))

    # Bottom: implied resolution (higher score = more output frames allocated)
    resolution = scores / scores.sum() * 256  # target_length
    axes[1].bar(range(len(resolution)), resolution, color='#FF5722', alpha=0.7, width=1.0)
    axes[1].set_ylabel('Allocated Frames')
    axes[1].set_xlabel('Input Time Frame')
    axes[1].set_xlim(0, len(scores))
    axes[1].axhline(y=256/len(scores), color='gray', linestyle='--', alpha=0.5, label='Uniform')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_frequency_warping(
    warp_positions: np.ndarray,
    n_freq_bins: int,
    save_path: str,
    f_min: float = 20.0,
    f_max: float = 11025.0,
    title: str = "Culture-Adaptive Frequency Warping",
):
    """Plot the learned frequency warping function vs. identity.

    Parameters
    ----------
    warp_positions : (F_out,) fractional input bin indices
    n_freq_bins : int, number of input bins
    save_path : str
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: warping function
    identity = np.linspace(0, n_freq_bins - 1, len(warp_positions))
    axes[0].plot(identity, identity, 'k--', alpha=0.5, label='Identity (mel baseline)')
    axes[0].plot(identity, warp_positions, 'b-', linewidth=2, label='Learned warping')
    axes[0].set_xlabel('Output Frequency Bin')
    axes[0].set_ylabel('Input Frequency Bin (read position)')
    axes[0].set_title(title)
    axes[0].legend()
    axes[0].set_aspect('equal')
    axes[0].grid(True, alpha=0.3)

    # Right: effective resolution (derivative of warp function)
    # Higher derivative = reading from wider input range = LESS resolution
    # Lower derivative = reading from narrower range = MORE resolution
    derivative = np.gradient(warp_positions)
    resolution = 1.0 / (derivative + 1e-6)
    resolution = resolution / resolution.max()  # normalize

    axes[1].fill_between(range(len(resolution)), resolution, alpha=0.7, color='#4CAF50')
    axes[1].set_xlabel('Output Frequency Bin')
    axes[1].set_ylabel('Relative Resolution')
    axes[1].set_title('Effective Frequency Resolution')
    axes[1].axhline(y=1.0/len(resolution)*len(resolution), color='gray',
                    linestyle='--', alpha=0.5, label='Uniform')
    axes[1].set_xlim(0, len(resolution))
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    genre_names: list[str],
    save_path: str,
    title: str = "Confusion Matrix",
    normalize: bool = True,
):
    """Plot confusion matrix heatmap."""
    if normalize:
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    else:
        cm_norm = cm.astype(float)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm_norm, annot=True, fmt='.2f' if normalize else 'd',
        xticklabels=genre_names, yticklabels=genre_names,
        cmap='Blues', ax=ax, vmin=0, vmax=1 if normalize else None,
    )
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_tsne_embeddings(
    features: np.ndarray,
    labels: np.ndarray,
    genre_names: list[str],
    save_path: str,
    title: str = "t-SNE of Learned Embeddings",
    perplexity: int = 30,
):
    """t-SNE visualization of learned feature embeddings.

    Parameters
    ----------
    features : (N, D) feature vectors
    labels : (N,) integer labels
    genre_names : list of class names
    save_path : str
    """
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, n_iter=1000)
    embeddings = tsne.fit_transform(features)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, len(genre_names)))

    for i, genre in enumerate(genre_names):
        mask = labels == i
        ax.scatter(
            embeddings[mask, 0], embeddings[mask, 1],
            c=[colors[i]], label=genre, alpha=0.7, s=30,
        )

    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.set_title(title)
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_ablation_comparison(
    results: dict[str, dict[str, float]],
    save_path: str,
    title: str = "Ablation Study: Toggle Comparison",
):
    """Bar chart comparing different toggle configurations.

    Parameters
    ----------
    results : dict mapping config_name → {'accuracy': ..., 'f1': ...}
    save_path : str
    """
    configs = list(results.keys())
    accuracies = [results[c]['accuracy'] for c in configs]
    f1_scores = [results[c]['f1'] for c in configs]

    x = np.arange(len(configs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', color='#2196F3')
    bars2 = ax.bar(x + width/2, f1_scores, width, label='F1 (macro)', color='#FF5722')

    ax.set_ylabel('Score')
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 1)
    ax.grid(True, axis='y', alpha=0.3)

    # Add value labels
    for bar in bars1 + bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def generate_all_visualizations(
    model,
    test_loader,
    genre_names: list[str],
    output_dir: str,
    device: torch.device,
):
    """Generate all Paper 1 visualizations from a trained model.

    Parameters
    ----------
    model : CultureAdaptiveDiffResClassifier
    test_loader : DataLoader
    genre_names : list[str]
    output_dir : str
    device : torch.device
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    all_features = []
    all_labels = []
    sample_info = None

    with torch.no_grad():
        for batch_idx, (waveforms, labels) in enumerate(test_loader):
            waveforms = waveforms.to(device)
            labels_dev = labels.to(device)

            output = model(waveforms, labels=labels_dev)

            all_features.append(output['features'].cpu().numpy())
            all_labels.append(labels.numpy())

            # Capture first batch info for DiffRes/FreqWarp visualization
            if batch_idx == 0:
                sample_info = output['info']

    all_features = np.concatenate(all_features, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # 1. DiffRes scores
    if sample_info and sample_info.get('diffres') is not None:
        scores = sample_info['diffres']['scores'][0].cpu().numpy()
        plot_diffres_scores(
            scores, str(output_dir / 'diffres_scores.png'),
            title="DiffRes Temporal Resolution Allocation"
        )
        print(f"[Viz] Saved DiffRes scores → {output_dir / 'diffres_scores.png'}")

    # 2. Frequency warping
    if sample_info and sample_info.get('freq_warp') is not None:
        warp = sample_info['freq_warp']['warp_positions'].cpu().numpy()
        plot_frequency_warping(
            warp, model.cfg['audio']['n_mels'],
            str(output_dir / 'freq_warping.png'),
            title="Learned Frequency Warping"
        )
        print(f"[Viz] Saved frequency warping → {output_dir / 'freq_warping.png'}")

    # 3. Confusion matrix
    from ..evaluation.metrics import compute_metrics
    all_logits = []
    all_lbls = []
    with torch.no_grad():
        for waveforms, labels in test_loader:
            output = model(waveforms.to(device))
            all_logits.append(output['logits'].cpu())
            all_lbls.append(labels)
    all_logits = torch.cat(all_logits)
    all_lbls = torch.cat(all_lbls)
    metrics = compute_metrics(all_logits, all_lbls, genre_names=genre_names)

    cm = metrics.get('val/confusion_matrix')
    if cm is None:
        # Try without prefix
        for k, v in metrics.items():
            if 'confusion_matrix' in k:
                cm = v
                break

    if cm is not None:
        plot_confusion_matrix(
            cm, genre_names, str(output_dir / 'confusion_matrix.png')
        )
        print(f"[Viz] Saved confusion matrix → {output_dir / 'confusion_matrix.png'}")

    # 4. t-SNE
    if len(all_features) > 10:
        plot_tsne_embeddings(
            all_features, all_labels, genre_names,
            str(output_dir / 'tsne_embeddings.png')
        )
        print(f"[Viz] Saved t-SNE → {output_dir / 'tsne_embeddings.png'}")
