#!/usr/bin/env python3
"""
download_datasets.py — Download and prepare non-Western music datasets.
========================================================================
Downloads Turkish Makam and/or Saraga (Hindustani/Carnatic) datasets
and organizes them into folder structure expected by the dataloader.

Usage:
  # Download Turkish Makam
  python scripts/download_datasets.py --turkish_makam

  # Download Saraga Hindustani
  python scripts/download_datasets.py --saraga_hindustani

  # Download Saraga Carnatic
  python scripts/download_datasets.py --saraga_carnatic

  # Download all non-Western datasets
  python scripts/download_datasets.py --all

  # Custom output directory
  python scripts/download_datasets.py --turkish_makam --output /path/to/data
"""

import argparse
import os
import json
import shutil
from pathlib import Path


def download_turkish_makam(output_dir: str):
    """Download and organize Turkish Makam dataset via mirdata."""
    dest = Path(output_dir) / 'turkish_makam'
    dest.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Downloading Turkish Makam Dataset")
    print(f"  Output: {dest}")
    print(f"{'='*60}\n")

    try:
        import mirdata
        makam = mirdata.initialize('turkish_makam')
        print("  Using mirdata. This may take a while...")
        print("  (Requires free Dunya account token on first run)")
        makam.download()
        tracks = makam.load_tracks()

        # Reorganize into genre/{makam}/ structure
        print(f"  Found {len(tracks)} tracks. Organizing by makam...")
        for track_id, track in tracks.items():
            makam_name = track.makam if hasattr(track, 'makam') else 'unknown'
            if makam_name and makam_name != 'unknown':
                makam_dir = dest / makam_name
                makam_dir.mkdir(exist_ok=True)
                # Copy or symlink audio file
                if hasattr(track, 'audio_path') and track.audio_path:
                    src = Path(track.audio_path)
                    if src.exists():
                        dst = makam_dir / src.name
                        if not dst.exists():
                            shutil.copy2(src, dst)

        print(f"  Done! Organized into: {dest}")
        _print_dataset_stats(dest)

    except ImportError:
        print("  mirdata not installed. Install with: pip install mirdata")
        print("  Alternatively, download manually from:")
        print("    https://dunya.compmusic.upf.edu/makam/")
        print("  And organize as: turkish_makam/{makam_name}/{files}.mp3")
    except Exception as e:
        print(f"  Error: {e}")
        print("  Try manual download from https://dunya.compmusic.upf.edu/makam/")


def download_saraga(tradition: str, output_dir: str):
    """Download and organize Saraga Hindustani or Carnatic dataset."""
    name = f'saraga_{tradition}'
    dest = Path(output_dir) / name
    dest.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Downloading Saraga {tradition.title()} Dataset")
    print(f"  Output: {dest}")
    print(f"{'='*60}\n")

    mirdata_name = f'saraga_{tradition}'

    try:
        import mirdata
        dataset = mirdata.initialize(mirdata_name)
        print("  Using mirdata. This may take a while...")
        dataset.download()
        tracks = dataset.load_tracks()

        # Reorganize into genre/{raga}/ structure
        print(f"  Found {len(tracks)} tracks. Organizing by raga...")
        for track_id, track in tracks.items():
            raga = None
            if hasattr(track, 'raaga') and track.raaga:
                # raaga might be a list or dict
                if isinstance(track.raaga, list) and len(track.raaga) > 0:
                    raga = track.raaga[0].get('name', None) if isinstance(track.raaga[0], dict) else str(track.raaga[0])
                elif isinstance(track.raaga, str):
                    raga = track.raaga
                elif isinstance(track.raaga, dict):
                    raga = track.raaga.get('name', None)

            if raga:
                raga_dir = dest / raga.lower().replace(' ', '_')
                raga_dir.mkdir(exist_ok=True)
                if hasattr(track, 'audio_path') and track.audio_path:
                    src = Path(track.audio_path)
                    if src.exists():
                        dst = raga_dir / src.name
                        if not dst.exists():
                            shutil.copy2(src, dst)

        print(f"  Done! Organized into: {dest}")
        _print_dataset_stats(dest)

    except ImportError:
        print("  mirdata not installed. Install with: pip install mirdata")
        print("  Alternatively, download manually from Zenodo:")
        if tradition == 'hindustani':
            print("    https://zenodo.org/record/1274768")
        else:
            print("    https://zenodo.org/record/1267903")
        print(f"  And organize as: {name}/{{raga_name}}/{{files}}.mp3")
    except Exception as e:
        print(f"  Error: {e}")
        zenodo_url = "https://zenodo.org/record/1274768" if tradition == 'hindustani' else "https://zenodo.org/record/1267903"
        print(f"  Try manual download from {zenodo_url}")


def _print_dataset_stats(dataset_dir: Path):
    """Print stats about the organized dataset."""
    subdirs = [d for d in dataset_dir.iterdir() if d.is_dir()]
    total_files = sum(len(list(d.glob('*.*'))) for d in subdirs)
    print(f"\n  Stats: {len(subdirs)} classes, {total_files} files")
    if subdirs:
        print(f"  Classes: {[d.name for d in sorted(subdirs)[:5]]}{'...' if len(subdirs) > 5 else ''}")


def main():
    parser = argparse.ArgumentParser(
        description='Download non-Western music datasets for cross-cultural classification.'
    )
    parser.add_argument('--turkish_makam', action='store_true',
                        help='Download Turkish Makam dataset')
    parser.add_argument('--saraga_hindustani', action='store_true',
                        help='Download Saraga Hindustani dataset')
    parser.add_argument('--saraga_carnatic', action='store_true',
                        help='Download Saraga Carnatic dataset')
    parser.add_argument('--all', action='store_true',
                        help='Download all non-Western datasets')
    parser.add_argument('--output', type=str, default='./data',
                        help='Output directory (default: ./data)')

    args = parser.parse_args()

    if not any([args.turkish_makam, args.saraga_hindustani,
                args.saraga_carnatic, args.all]):
        parser.print_help()
        print("\nError: specify at least one dataset to download.")
        return

    if args.all or args.turkish_makam:
        download_turkish_makam(args.output)

    if args.all or args.saraga_hindustani:
        download_saraga('hindustani', args.output)

    if args.all or args.saraga_carnatic:
        download_saraga('carnatic', args.output)

    print(f"\n{'='*60}")
    print("  All downloads complete!")
    print(f"  Data directory: {args.output}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
