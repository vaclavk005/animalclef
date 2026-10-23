"""Generate Kaggle submission.csv from test embeddings.

Supports:
- Generating predictions using Agglomerative Clustering or DBSCAN.
- Automatic parameter loading from experiment runs (runs/<exp_id>/config.json).
- Custom per-species parameters and lizard parameter fallback.
- Validation of format, row count, and image alignment against sample_submission.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
TEST_EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings" / "test"
RUNS_DIR = PROJECT_ROOT / "runs"
SAMPLE_SUBMISSION_PATH = DATA_DIR / "sample_submission.csv"

TEST_DATASETS = [
    "LynxID2025",
    "SalamanderID2025",
    "SeaTurtleID2022",
    "TexasHornedLizards",
]

# Default parameters from starter notebook
DEFAULT_DBSCAN_PARAMS = {
    "LynxID2025": 0.30,
    "SalamanderID2025": 0.20,
    "SeaTurtleID2022": 0.40,
    "TexasHornedLizards": 0.24,
}

# Default parameters from tuned agglomerative run (exp03)
DEFAULT_AGGLOMERATIVE_PARAMS = {
    "LynxID2025": 0.58,
    "SalamanderID2025": 0.23,
    "SeaTurtleID2022": 0.38,
    "TexasHornedLizards": 0.38,  # Derived from SeaTurtleID2022 (fellow reptile)
}


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------


def load_test_embeddings(dataset_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load test embeddings and image IDs for a given dataset.

    Args:
        dataset_name: Name of the dataset (e.g., 'LynxID2025').

    Returns:
        Tuple of (embeddings array, image_ids array).

    Raises:
        FileNotFoundError: If the test NPZ file is missing.
    """
    path = TEST_EMBEDDINGS_DIR / f"{dataset_name}_test.npz"
    if not path.exists():
        raise FileNotFoundError(f"Test embeddings not found at {path}")

    data = np.load(path, allow_pickle=True)
    return data["embeddings"], data["image_ids"]


# ---------------------------------------------------------------------------
# Clustering helpers
# ---------------------------------------------------------------------------


def relabel_negatives(labels: np.ndarray) -> np.ndarray:
    """Relabel DBSCAN noise points (-1) as unique singleton clusters.

    Args:
        labels: 1D array of cluster labels where noise is represented by -1.

    Returns:
        1D array with noise labels replaced by unique non-negative integer IDs.
    """
    labels = labels.copy()
    neg_idx = np.where(labels == -1)[0]
    if len(neg_idx) > 0:
        start_id = labels.max() + 1 if labels.max() >= 0 else 0
        new_labels = np.arange(start_id, start_id + len(neg_idx))
        labels[neg_idx] = new_labels
    return labels


def run_dbscan(
    features: np.ndarray,
    eps: float,
    min_samples: int = 2,
) -> np.ndarray:
    """Run DBSCAN clustering using the starter notebook distance formula.

    Args:
        features: Feature embeddings of shape (n_samples, n_features).
        eps: Maximum distance between two samples for neighborhood query.
        min_samples: Number of samples in a neighborhood for core point.

    Returns:
        1D array of assigned cluster labels.
    """
    sim_matrix = cosine_similarity(features)
    max_sim = np.max(sim_matrix)
    distance = (max_sim - np.maximum(sim_matrix, 0.0)) / max_sim
    clustering = DBSCAN(eps=eps, metric="precomputed", min_samples=min_samples)
    clusters = clustering.fit(distance)
    return relabel_negatives(clusters.labels_)


def run_agglomerative(
    features: np.ndarray,
    threshold: float,
    linkage: str = "average",
) -> np.ndarray:
    """Run Agglomerative Clustering on cosine distance.

    Args:
        features: Feature embeddings of shape (n_samples, n_features).
        threshold: Linkage distance threshold above which clusters are not merged.
        linkage: Linkage criterion (default: 'average').

    Returns:
        1D array of assigned cluster labels.
    """
    sim_matrix = cosine_similarity(features)
    dist_matrix = np.clip(1.0 - sim_matrix, 0.0, 2.0)
    model = AgglomerativeClustering(
        metric="precomputed",
        linkage=linkage,
        distance_threshold=float(threshold),
        n_clusters=None,
    )
    return model.fit_predict(dist_matrix)


# ---------------------------------------------------------------------------
# Parameter resolution
# ---------------------------------------------------------------------------


def resolve_parameters(
    method: str,
    exp_id: str | None = None,
    custom_params: dict[str, float] | None = None,
    lizard_param: float | None = None,
) -> dict[str, float]:
    """Resolve per-species clustering parameters from config, defaults, or input.

    Args:
        method: Clustering method ('dbscan' or 'agglomerative').
        exp_id: Optional experiment ID to load parameters from (runs/<exp_id>/config.json).
        custom_params: Optional explicit mapping of {dataset: param}.
        lizard_param: Optional explicit override for TexasHornedLizards.

    Returns:
        Dict mapping each of the 4 test datasets to its clustering parameter.
    """
    base_defaults = (
        DEFAULT_AGGLOMERATIVE_PARAMS if method == "agglomerative" else DEFAULT_DBSCAN_PARAMS
    )
    resolved = dict(base_defaults)

    if exp_id:
        config_path = RUNS_DIR / exp_id / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Experiment config not found at {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        params_entry = config.get("params", {})
        species_dict = (
            params_entry.get("threshold_per_species")
            or params_entry.get("eps_per_species")
            or {}
        )
        for sp, val in species_dict.items():
            resolved[sp] = float(val)
        print(f"[info] Loaded parameters from {config_path}: {species_dict}")

    if custom_params:
        resolved.update(custom_params)

    if lizard_param is not None:
        resolved["TexasHornedLizards"] = float(lizard_param)
    elif "TexasHornedLizards" not in resolved:
        # Fallback for lizard (reptile, same as sea turtle)
        turtle_param = resolved.get("SeaTurtleID2022", 0.38)
        resolved["TexasHornedLizards"] = turtle_param
        print(f"[info] Using SeaTurtle threshold ({turtle_param}) for TexasHornedLizards")

    return resolved


# ---------------------------------------------------------------------------
# Submission generation
# ---------------------------------------------------------------------------


def generate_submission(
    method: str = "agglomerative",
    exp_id: str | None = None,
    params: dict[str, float] | None = None,
    lizard_param: float | None = None,
    output_path: str | Path = "submission.csv",
) -> pd.DataFrame:
    """Generate and validate a submission CSV file for AnimalCLEF 2026.

    Args:
        method: 'agglomerative' or 'dbscan'.
        exp_id: Optional experiment run ID to take parameters from.
        params: Optional explicit per-species parameters.
        lizard_param: Optional override for TexasHornedLizards parameter.
        output_path: Destination path for submission CSV.

    Returns:
        The generated submission DataFrame with ['image_id', 'cluster'].
    """
    method = method.lower()
    if method not in ("agglomerative", "dbscan"):
        raise ValueError(f"Unsupported method: {method}. Use 'agglomerative' or 'dbscan'.")

    active_params = resolve_parameters(
        method=method,
        exp_id=exp_id,
        custom_params=params,
        lizard_param=lizard_param,
    )

    print(f"\nGenerating submission using '{method}' with parameters:")
    for ds, val in active_params.items():
        print(f"  {ds:22s}: {val:.3f}")

    results_list: list[pd.DataFrame] = []

    for dataset_name in TEST_DATASETS:
        features, img_ids = load_test_embeddings(dataset_name)
        param_val = active_params[dataset_name]

        if method == "agglomerative":
            labels = run_agglomerative(features, threshold=param_val, linkage="average")
        else:
            labels = run_dbscan(features, eps=param_val, min_samples=2)

        n_clusters = len(np.unique(labels))
        print(f"  {dataset_name:22s}: {len(img_ids):4d} images -> {n_clusters:4d} clusters")

        df_ds = pd.DataFrame({
            "image_id": img_ids.astype(str),
            "cluster": [f"cluster_{dataset_name}_{lbl}" for lbl in labels],
        })
        results_list.append(df_ds)

    results_all = pd.concat(results_list, ignore_index=True)

    # Align with sample_submission.csv format and ordering
    if not SAMPLE_SUBMISSION_PATH.exists():
        raise FileNotFoundError(f"Missing sample_submission at {SAMPLE_SUBMISSION_PATH}")

    sample_sub = pd.read_csv(SAMPLE_SUBMISSION_PATH)
    sample_sub["image_id"] = sample_sub["image_id"].astype(str)

    submission = sample_sub[["image_id"]].merge(results_all, on="image_id", how="left")

    # Quality checks
    if submission["cluster"].isna().any():
        n_missing = submission["cluster"].isna().sum()
        raise ValueError(f"Submission contains {n_missing} unassigned image_ids!")

    if len(submission) != len(sample_sub):
        raise ValueError(
            f"Row count mismatch: expected {len(sample_sub)}, got {len(submission)}"
        )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(out_file, index=False)
    print(f"\n[success] Submission successfully written to {out_file.resolve()}")
    print(f"Total rows: {len(submission)}, Columns: {list(submission.columns)}")
    print("\nFirst 5 rows:")
    print(submission.head())

    return submission


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate AnimalCLEF 2026 submission CSV.")
    parser.add_argument(
        "--method",
        type=str,
        default="agglomerative",
        choices=["agglomerative", "dbscan"],
        help="Clustering method to use (default: agglomerative)",
    )
    parser.add_argument(
        "--exp-id",
        type=str,
        default=None,
        help="Experiment ID to pull parameters from (e.g., exp03_agglomerative_average)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="submission.csv",
        help="Path to output submission CSV (default: submission.csv)",
    )
    parser.add_argument(
        "--lizard-param",
        type=float,
        default=None,
        help="Explicit parameter (threshold or eps) for TexasHornedLizards",
    )
    args = parser.parse_args()

    generate_submission(
        method=args.method,
        exp_id=args.exp_id,
        lizard_param=args.lizard_param,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()

