"""Validation framework for AnimalCLEF 2026 clustering experiments.

Handles:
- Realistic 3-way identity split: train_only / overlap / new
  - train_only (~50%): all images in gallery only
  - overlap   (~25%): images split between gallery and query (Lookup)
  - new       (~25%): all images in query only (Discovery)
- Per-species ARI evaluation on query images
- Stable parameter selection (smoothed plateau, conservative bias)
- Atomic JSONL logging + per-run artifact saving
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings"
RUNS_DIR = PROJECT_ROOT / "runs"
SUMMARY_PATH = PROJECT_ROOT / "experiments_summary.jsonl"
SPLIT_CACHE_PATH = PROJECT_ROOT / "val_split.json"

# Datasets that have training labels (TexasHornedLizards is test-only)
DATASETS_WITH_LABELS = ["LynxID2025", "SalamanderID2025", "SeaTurtleID2022"]

# Directory name mapping per dataset
SPECIES_DIR_MAP = {
    "LynxID2025": "lynx",
    "SalamanderID2025": "salamander",
    "SeaTurtleID2022": "seaturtle",
    "TexasHornedLizards": "horned_lizard",
}

# Default backbone model per dataset
DEFAULT_SPECIES_MODELS = {
    "LynxID2025": "miewid",
    "SalamanderID2025": "megadescriptor",
    "SeaTurtleID2022": "megadescriptor",
    "TexasHornedLizards": "miewid",
}

# Friendly short names for JSONL columns
_SPECIES_SHORT = {
    "LynxID2025": "lynx",
    "SalamanderID2025": "salamander",
    "SeaTurtleID2022": "turtle",
}


# ---------------------------------------------------------------------------
# JSON serialization helper
# ---------------------------------------------------------------------------


def _json_default(obj: Any) -> Any:
    """Fallback JSON serializer for NumPy scalar types, arrays, and Path objects.

    Args:
        obj: Object to serialize.

    Returns:
        JSON-serializable representation of the object.

    Raises:
        TypeError: If the object cannot be converted to a serializable type.
    """
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------


def load_metadata() -> pd.DataFrame:
    """Load the full metadata CSV and return only train rows with labels."""
    df = pd.read_csv(DATA_DIR / "metadata.csv")
    train = df[(df["split"] == "train") & df["identity"].notna()].copy()
    train["image_id"] = train["image_id"].astype(int)
    return train


def resolve_embedding_path(
    dataset_name: str,
    split: str = "train",
    model: str | None = None,
    crop_mode: str = "original",
) -> Path:
    """Resolve path to embedding .npz file.

    Path layout: embeddings/<species>/<crop_mode>/<split>_<model>.npz
    Falls back to 'original' when requested crop_mode file is missing
    (e.g. TexasHornedLizards has no cropped version).

    Args:
        dataset_name: Dataset identifier (e.g., 'LynxID2025').
        split: Dataset split ('train' or 'test').
        model: Backbone model ('miewid', 'megadescriptor', etc.). If None, selects default.
        crop_mode: 'original' or 'cropped'.

    Returns:
        Path to the resolved .npz file.

    Raises:
        FileNotFoundError: If the embedding file cannot be found.
    """
    selected_model = model or DEFAULT_SPECIES_MODELS.get(dataset_name, "megadescriptor")
    species_dir = SPECIES_DIR_MAP.get(dataset_name, dataset_name.lower())

    primary = EMBEDDINGS_DIR / species_dir / crop_mode / f"{split}_{selected_model}.npz"
    # Fallback to original when cropped version doesn't exist (e.g. TexasHornedLizards)
    original_fallback = EMBEDDINGS_DIR / species_dir / "original" / f"{split}_{selected_model}.npz"

    if primary.exists():
        return primary
    if original_fallback.exists():
        return original_fallback

    raise FileNotFoundError(
        f"Embedding file not found for dataset '{dataset_name}' (split='{split}'). "
        f"Checked: '{primary}' and '{original_fallback}'."
    )


def verify_configured_embeddings(
    datasets: list[str],
    crop_mode_per_species: dict[str, str],
    model_per_species: dict[str, str],
) -> None:
    """Verify primary embedding files exist for every species and split without fallback.

    Args:
        datasets: Dataset names to verify.
        crop_mode_per_species: Mapping of dataset name -> expected crop mode.
        model_per_species: Mapping of dataset name -> model name.

    Raises:
        FileNotFoundError: If any primary embedding file is missing.
    """
    for dataset_name in datasets:
        crop_mode = crop_mode_per_species.get(dataset_name, "original")
        model_name = model_per_species.get(
            dataset_name, DEFAULT_SPECIES_MODELS.get(dataset_name, "megadescriptor")
        )
        species_dir = SPECIES_DIR_MAP.get(dataset_name, dataset_name.lower())
        splits = ["train", "test"] if dataset_name in DATASETS_WITH_LABELS else ["test"]
        for split in splits:
            expected_path = EMBEDDINGS_DIR / species_dir / crop_mode / f"{split}_{model_name}.npz"
            if not expected_path.exists():
                raise FileNotFoundError(
                    f"Missing required {crop_mode} embedding for {dataset_name}: {expected_path}"
                )


def load_embeddings(
    dataset_name: str,
    split: str = "train",
    model: str | None = None,
    crop_mode: str = "original",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load precomputed embeddings for a dataset.

    Args:
        dataset_name: Name of dataset (e.g., 'LynxID2025').
        split: Split name ('train' or 'test'). Defaults to 'train'.
        model: Backbone model name. Defaults to species default.
        crop_mode: Crop mode ('original' or 'cropped'). Defaults to 'original'.

    Returns:
        Tuple of (embeddings, image_ids, labels).
    """
    path = resolve_embedding_path(
        dataset_name=dataset_name,
        split=split,
        model=model,
        crop_mode=crop_mode,
    )
    data = np.load(path, allow_pickle=True)
    labels = data["labels"] if "labels" in data else np.array([])
    return data["embeddings"], data["image_ids"], labels


# ---------------------------------------------------------------------------
# Validation split: 3-way (train_only / overlap / new)
# ---------------------------------------------------------------------------


def get_or_create_split(
    metadata: pd.DataFrame,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Create or load a cached 3-way identity-level validation split.

    For each dataset, identities are split into three groups:
    - **train_only** (~50%): all images → gallery. These identities are
      known at 'training time' but never queried.
    - **overlap** (~25%): images split 50/50 between gallery and query.
      Simulates Lookup (re-identification of known individuals).
    - **new** (~25%): all images → query only. Simulates Discovery
      (clustering of previously unseen individuals).

    Only identities with >= 2 images are eligible for the overlap group
    (need at least 1 image on each side). Single-image identities are
    redistributed to train_only or new.

    Returns:
        ``{dataset_name: {"gallery_image_ids": [...], "query_image_ids": [...],
        "identity_split": {"train_only": [...], "overlap": [...], "new": [...]}}}``
    """
    if SPLIT_CACHE_PATH.exists():
        with open(SPLIT_CACHE_PATH, "r") as f:
            return json.load(f)

    rng = np.random.RandomState(seed)
    splits: dict[str, dict[str, Any]] = {}

    for dataset_name in DATASETS_WITH_LABELS:
        group = metadata[metadata["dataset"] == dataset_name]
        all_ids = group["identity"].unique().copy()
        rng.shuffle(all_ids)

        # Count images per identity for filtering
        id_counts = group.groupby("identity")["image_id"].count()
        multi_image_ids = set(id_counts[id_counts >= 2].index)

        n = len(all_ids)
        n_train_only = int(0.50 * n)
        n_overlap_target = int(0.25 * n)

        # Initial assignment
        train_only_ids = list(all_ids[:n_train_only])
        overlap_candidates = list(all_ids[n_train_only : n_train_only + n_overlap_target])
        new_ids = list(all_ids[n_train_only + n_overlap_target :])

        # Filter overlap: only identities with >= 2 images can be overlap.
        # Single-image identities go to new (so they appear in query).
        overlap_ids = []
        for oid in overlap_candidates:
            if oid in multi_image_ids:
                overlap_ids.append(oid)
            else:
                new_ids.append(oid)

        # Build gallery and query image lists
        gallery_img_ids: list[int] = []
        query_img_ids: list[int] = []

        # Train-only: all images → gallery
        gallery_img_ids.extend(
            group[group["identity"].isin(train_only_ids)]["image_id"].tolist()
        )

        # Overlap: split images 50/50
        for oid in overlap_ids:
            oid_images = group[group["identity"] == oid]["image_id"].values.copy()
            rng.shuffle(oid_images)
            split_point = max(1, len(oid_images) // 2)
            gallery_img_ids.extend(oid_images[:split_point].tolist())
            query_img_ids.extend(oid_images[split_point:].tolist())

        # New: all images → query
        query_img_ids.extend(
            group[group["identity"].isin(new_ids)]["image_id"].tolist()
        )

        splits[dataset_name] = {
            "gallery_image_ids": gallery_img_ids,
            "query_image_ids": query_img_ids,
            "identity_split": {
                "train_only": train_only_ids,
                "overlap": overlap_ids,
                "new": new_ids,
            },
        }

        n_overlap_imgs = sum(
            1 for img in query_img_ids
            if group.loc[group["image_id"] == img, "identity"].iloc[0] in overlap_ids
        ) if overlap_ids else 0
        n_new_imgs = len(query_img_ids) - n_overlap_imgs

        print(
            f"  {dataset_name}: "
            f"{len(train_only_ids)} train-only, "
            f"{len(overlap_ids)} overlap, "
            f"{len(new_ids)} new identities | "
            f"gallery={len(gallery_img_ids)}, "
            f"query={len(query_img_ids)} "
            f"(~{n_overlap_imgs} lookup + ~{n_new_imgs} discovery)"
        )

    with open(SPLIT_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2, default=_json_default)
    print(f"Validation split saved to {SPLIT_CACHE_PATH}")
    return splits


# ---------------------------------------------------------------------------
# Embedding filtering helpers
# ---------------------------------------------------------------------------


def _filter_embeddings(
    dataset_name: str,
    image_ids: list[int],
    model: str | None = None,
    crop_mode: str = "original",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (features, image_ids, labels) for a subset of images."""
    embeddings, all_ids, all_labels = load_embeddings(
        dataset_name, split="train", model=model, crop_mode=crop_mode
    )
    mask = np.isin(all_ids, image_ids)
    return embeddings[mask], all_ids[mask], all_labels[mask]


def get_query_embeddings(
    dataset_name: str,
    split_info: dict[str, Any],
    model: str | None = None,
    crop_mode: str = "original",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (features, image_ids, labels) for query images."""
    return _filter_embeddings(
        dataset_name, split_info["query_image_ids"], model=model, crop_mode=crop_mode
    )


def get_gallery_embeddings(
    dataset_name: str,
    split_info: dict[str, Any],
    model: str | None = None,
    crop_mode: str = "original",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (features, image_ids, labels) for gallery images."""
    return _filter_embeddings(
        dataset_name, split_info["gallery_image_ids"], model=model, crop_mode=crop_mode
    )


# ---------------------------------------------------------------------------
# Stable parameter selection
# ---------------------------------------------------------------------------


def _moving_average(arr: np.ndarray, window: int = 5) -> np.ndarray:
    """Simple centered moving average (no scipy dependency).

    Args:
        arr: 1D array of values to smooth.
        window: Smoothing window size. If even, increments by 1 to ensure
            symmetric edge padding and array length preservation.

    Returns:
        1D array with the exact same length as ``arr``.
    """
    if len(arr) == 0:
        return np.array([], dtype=float)
    if window % 2 == 0:
        window += 1
    if window <= 1 or len(arr) <= 1:
        return arr.copy().astype(float)

    kernel = np.ones(window) / window
    # Pad edges to avoid shrinkage and maintain input length
    pad = window // 2
    padded = np.pad(arr, pad, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def find_stable_param(
    param_grid: np.ndarray,
    ari_scores: np.ndarray,
    window: int = 5,
    plateau_frac: float = 0.95,
) -> tuple[float, int, np.ndarray]:
    """Find a stable, conservative parameter value from a grid search.

    Instead of picking the raw argmax (which may be a noisy spike), this:
    1. Smooths the ARI curve with a moving average.
    2. Identifies the plateau region (>= ``plateau_frac`` * peak).
    3. Picks a conservative value at the **lower quarter** of the plateau
       (= stricter merging = more clusters = over-clustering bias, which
       is safer for ARI where under-clustering hurts more).

    Args:
        param_grid: 1D array of parameter values (eps or threshold).
        ari_scores: 1D array of corresponding ARI scores.
        window: Smoothing window size.
        plateau_frac: Fraction of peak to define the plateau.

    Returns:
        ``(chosen_param, chosen_index, smoothed_scores)``
    """
    scores = np.array(ari_scores, dtype=float)
    if len(param_grid) != len(scores):
        raise ValueError(
            f"param_grid length ({len(param_grid)}) must match ari_scores length ({len(scores)})"
        )
    smoothed = _moving_average(scores, window)

    peak_idx = int(np.argmax(smoothed))
    peak_val = smoothed[peak_idx]

    if peak_val <= 0:
        # All zeros or negative — just return the raw argmax
        return float(param_grid[peak_idx]), peak_idx, smoothed

    # Find plateau region
    plateau_mask = smoothed >= plateau_frac * peak_val
    plateau_indices = np.where(plateau_mask)[0]

    if len(plateau_indices) < 3:
        # Very narrow peak — use smoothed argmax
        return float(param_grid[peak_idx]), peak_idx, smoothed

    # Conservative bias: pick the lower 25th percentile of the plateau
    # (smaller param → more clusters → over-clustering → safer)
    conservative_idx = plateau_indices[len(plateau_indices) // 4]
    return float(param_grid[conservative_idx]), int(conservative_idx), smoothed


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate(
    predictions: dict[int | str, Any],
    val_splits: dict[str, dict[str, Any]],
    metadata: pd.DataFrame,
) -> dict[str, float]:
    """Compute per-species and mean ARI on query images.

    Args:
        predictions: ``{image_id: cluster_label}`` mapping, accepting int or str keys
            and arbitrary cluster labels (strings, integers, numpy types).
        val_splits: as returned by :func:`get_or_create_split`
        metadata: train metadata DataFrame

    Returns:
        Dict with ``ari_lynx``, ``ari_salamander``, ``ari_turtle``, ``ari_mean``.
    """
    scores: dict[str, float] = {}

    for dataset_name, split_info in val_splits.items():
        query_ids = split_info["query_image_ids"]
        sub = metadata[metadata["image_id"].isin(query_ids)].copy()
        y_true = sub["identity"].values
        y_pred = [
            predictions[int(img_id)] if int(img_id) in predictions else predictions[str(img_id)]
            for img_id in sub["image_id"]
        ]
        short = _SPECIES_SHORT[dataset_name]
        scores[f"ari_{short}"] = round(float(adjusted_rand_score(y_true, y_pred)), 6)

    per_species = [v for k, v in scores.items() if k.startswith("ari_")]
    scores["ari_mean"] = round(float(np.mean(per_species)), 6)
    return scores


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def log_experiment(
    exp_id: str,
    method: str,
    features: str,
    params: dict[str, Any],
    scores: dict[str, float],
    notes: str = "",
) -> None:
    """Append one JSONL row to the central summary file."""
    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "exp_id": exp_id,
        "method": method,
        "features": features,
        "params": params,
        **scores,
        "notes": notes,
    }
    with open(SUMMARY_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
    print(f"[log] Result appended to {SUMMARY_PATH}")


def save_run_artifacts(
    exp_id: str,
    predictions: dict[int | str, Any],
    scores: dict[str, float],
    params: dict[str, Any],
    notes: str = "",
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save detailed per-run artifacts under ``runs/<exp_id>/``.

    Saved files:
    - ``predictions.json``: full ``{image_id: cluster_label}``
    - ``scores.json``: ARI scores
    - ``config.json``: parameters + notes
    - (optional) any extra dicts passed via ``extra``
    """
    run_dir = RUNS_DIR / exp_id
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / "predictions.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in predictions.items()}, f, indent=2, default=_json_default)

    with open(run_dir / "scores.json", "w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2, default=_json_default)

    config = {"exp_id": exp_id, "params": params, "notes": notes}
    with open(run_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, default=_json_default)

    if extra:
        for name, data in extra.items():
            with open(run_dir / f"{name}.json", "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, default=_json_default)

    print(f"[log] Run artifacts saved to {run_dir}")
    return run_dir


# ---------------------------------------------------------------------------
# Validation split inspection report
# ---------------------------------------------------------------------------


def print_validation_report() -> None:
    """Print an exhaustive summary of the current validation split and orientations."""
    metadata = load_metadata()
    val_splits = get_or_create_split(metadata)

    sep_double = "=" * 80
    sep_single = "-" * 80

    print(sep_double)
    print(" ANIMALCLEF 2026: VALIDATION SPLIT DETAILED REPORT")
    print(f" Split cache file: {SPLIT_CACHE_PATH.resolve()}")
    print(sep_double)

    # 1. High-level summary table
    summary_rows = []
    for ds in DATASETS_WITH_LABELS:
        sinfo = val_splits[ds]
        id_split = sinfo["identity_split"]
        sub = metadata[metadata["dataset"] == ds]

        n_identities = sub["identity"].nunique()
        n_images = len(sub)

        n_train_only_ids = len(id_split["train_only"])
        n_overlap_ids = len(id_split["overlap"])
        n_new_ids = len(id_split["new"])

        g_imgs = len(sinfo["gallery_image_ids"])
        q_imgs = len(sinfo["query_image_ids"])

        q_sub = sub[sub["image_id"].isin(sinfo["query_image_ids"])]
        q_lookup_imgs = sum(q_sub["identity"].isin(id_split["overlap"]))
        q_discovery_imgs = sum(q_sub["identity"].isin(id_split["new"]))

        summary_rows.append({
            "Dataset": ds,
            "Total IDs": n_identities,
            "Total Imgs": n_images,
            "Train-only IDs": f"{n_train_only_ids} ({n_train_only_ids/n_identities*100:.1f}%)",
            "Overlap IDs": f"{n_overlap_ids} ({n_overlap_ids/n_identities*100:.1f}%)",
            "New IDs": f"{n_new_ids} ({n_new_ids/n_identities*100:.1f}%)",
            "Gallery Imgs": g_imgs,
            "Query Imgs": q_imgs,
            "Query Lookup": f"{q_lookup_imgs} ({q_lookup_imgs/q_imgs*100:.1f}%)",
            "Query Discovery": f"{q_discovery_imgs} ({q_discovery_imgs/q_imgs*100:.1f}%)",
        })

    df_summary = pd.DataFrame(summary_rows)
    print("\n1. GLOBAL SPLIT OVERVIEW")
    print(df_summary.to_string(index=False))

    # 2. Detailed per-species analysis
    print(f"\n{sep_single}")
    print("2. PER-SPECIES DEEP DIVE (Identities, Dominance & Orientations)")
    print(sep_single)

    for ds in DATASETS_WITH_LABELS:
        sinfo = val_splits[ds]
        id_split = sinfo["identity_split"]
        sub = metadata[metadata["dataset"] == ds].copy()

        g_ids = set(sinfo["gallery_image_ids"])
        q_ids = set(sinfo["query_image_ids"])

        sub["role"] = "unknown"
        sub.loc[sub["image_id"].isin(g_ids), "role"] = "Gallery"
        sub.loc[sub["image_id"].isin(q_ids), "role"] = "Query"

        sub["group"] = "unknown"
        sub.loc[sub["identity"].isin(id_split["train_only"]), "group"] = "train_only"
        sub.loc[sub["identity"].isin(id_split["overlap"]), "group"] = "overlap (Lookup)"
        sub.loc[sub["identity"].isin(id_split["new"]), "group"] = "new (Discovery)"

        sub["orientation_clean"] = sub["orientation"].fillna("unspecified")

        # Embedding info
        feats, all_ids, _ = load_embeddings(ds)

        print(f"\n>>> [{ds}] <<<")
        print(f"  Embedding shape:       {feats.shape} (dim={feats.shape[1]})")
        print(f"  Total labeled samples: {len(sub)} across {sub['identity'].nunique()} unique identities")
        print(f"  Gallery samples:       {len(g_ids)} ({len(g_ids)/len(sub)*100:.1f}%)")
        print(f"  Query samples:         {len(q_ids)} ({len(q_ids)/len(sub)*100:.1f}%)")

        # Query identity distribution stats
        q_sub = sub[sub["role"] == "Query"]
        q_id_counts = q_sub["identity"].value_counts()
        print("\n  [Query Set Identity Statistics]")
        print(
            f"  Unique query identities: {len(q_id_counts)} "
            f"({len(id_split['overlap'])} known overlap + {len(id_split['new'])} novel discovery)"
        )
        print(
            f"  Images per query ID:     min={q_id_counts.min()}, "
            f"median={q_id_counts.median():.1f}, "
            f"mean={q_id_counts.mean():.1f}, "
            f"max={q_id_counts.max()}"
        )
        print("  Top 5 dominant query identities:")
        for rank, (ident, count) in enumerate(q_id_counts.head(5).items(), 1):
            grp = "overlap" if ident in id_split["overlap"] else "new"
            print(f"    {rank}. {ident} [{grp}]: {count} images ({count/len(q_sub)*100:.1f}% of query)")

        # Orientation crosstab
        print("\n  [Orientation Breakdown by Split Role & Group]")
        ct = pd.crosstab(
            sub["orientation_clean"],
            [sub["role"], sub["group"]],
            margins=True,
            margins_name="Total",
        )
        print(ct.to_string())

        # Overlap flank/orientation cross-match check
        g_sub = sub[sub["role"] == "Gallery"]
        overlap_ids = set(id_split["overlap"])
        q_overlap = q_sub[q_sub["identity"].isin(overlap_ids)]

        g_ori_per_id = g_sub.groupby("identity")["orientation_clean"].apply(set)
        matching_ori = 0
        total_overlap = len(q_overlap)

        for _, row in q_overlap.iterrows():
            ident = row["identity"]
            ori = row["orientation_clean"]
            if ident in g_ori_per_id and ori in g_ori_per_id[ident]:
                matching_ori += 1

        pct_match = (matching_ori / total_overlap) * 100 if total_overlap else 0
        print(
            f"\n  [Lookup Feasibility]: {matching_ori}/{total_overlap} ({pct_match:.1f}%) "
            f"overlap query images share the EXACT SAME orientation with their gallery reference."
        )

    print(f"\n{sep_double}")
    print(" NOTICE ON TEXAS HORNED LIZARDS (TexasHornedLizards)")
    print(" TexasHornedLizards has NO training data in the competition.")
    print(" It is evaluated purely as Discovery on the 274 test images.")
    print(sep_double + "\n")


def main() -> None:
    """CLI entrypoint for running the validator report."""
    print_validation_report()


if __name__ == "__main__":
    main()
