"""L2 normalization utility for AnimalCLEF 2026 feature embeddings.

Scans the embeddings directory recursively, normalizes embedding vectors
to unit L2 norm, and saves them alongside original files with a `_l2` suffix.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np


def normalize_embedding_file(
    source_path: Path,
    target_path: Path,
    overwrite: bool = False,
    eps: float = 1e-12,
) -> bool:
    """Loads an .npz file, applies L2 normalization to 'embeddings', and saves it.

    Args:
        source_path: Path to the input .npz file containing an 'embeddings' array.
        target_path: Path to save the normalized .npz file.
        overwrite: If True, existing target files are overwritten.
        eps: Small epsilon constant to prevent division by zero.

    Returns:
        True if the file was processed and saved, False if skipped.
    """
    if target_path.exists() and not overwrite:
        print(f"[SKIPPED] Target already exists: {target_path}")
        return False

    with np.load(source_path, allow_pickle=True) as npz_data:
        if "embeddings" not in npz_data:
            print(f"[SKIPPED] No 'embeddings' key found in {source_path}")
            return False

        data_dict: dict[str, Any] = {key: npz_data[key] for key in npz_data.files}

    embeddings: np.ndarray = data_dict["embeddings"].astype(np.float32)
    original_norms: np.ndarray = np.linalg.norm(embeddings, axis=1, keepdims=True)
    safe_norms: np.ndarray = np.maximum(original_norms, eps)

    normalized_embeddings: np.ndarray = embeddings / safe_norms
    data_dict["embeddings"] = normalized_embeddings

    target_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target_path, **data_dict)

    new_norms: np.ndarray = np.linalg.norm(normalized_embeddings, axis=1)
    print(
        f"[SAVED] {source_path.name} -> {target_path.name}\n"
        f"  Shape: {normalized_embeddings.shape} | "
        f"Orig norm: [{original_norms.min():.2f}, {original_norms.max():.2f}] -> "
        f"New norm: [{new_norms.min():.4f}, {new_norms.max():.4f}]"
    )
    return True


def normalize_all_embeddings(
    embeddings_dir: Path,
    overwrite: bool = False,
) -> tuple[int, int]:
    """Recursively processes all .npz files in the given directory.

    Args:
        embeddings_dir: Root directory containing embeddings.
        overwrite: Whether to overwrite existing normalized files.

    Returns:
        A tuple of (processed_count, total_candidate_files).
    """
    if not embeddings_dir.is_dir():
        raise FileNotFoundError(f"Embeddings directory does not exist: {embeddings_dir}")

    # Search all .npz files that do not already end in '_l2.npz'
    candidate_files = [
        path for path in sorted(embeddings_dir.rglob("*.npz"))
        if not path.stem.endswith("_l2")
    ]

    print(f"Found {len(candidate_files)} candidate embedding files in '{embeddings_dir}'.")
    processed_count = 0

    for source_path in candidate_files:
        target_path = source_path.with_name(f"{source_path.stem}_l2.npz")
        if normalize_embedding_file(source_path, target_path, overwrite=overwrite):
            processed_count += 1

    print(
        f"\nNormalization complete: {processed_count}/{len(candidate_files)} "
        f"files saved with '_l2' suffix."
    )
    return processed_count, len(candidate_files)


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="L2-normalize AnimalCLEF embedding files (.npz)."
    )
    parser.add_argument(
        "--embeddings-dir",
        type=Path,
        default=Path("embeddings"),
        help="Path to directory containing embeddings (default: embeddings).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing '_l2.npz' files if they already exist.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    normalize_all_embeddings(
        embeddings_dir=args.embeddings_dir,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
