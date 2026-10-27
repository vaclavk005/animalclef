"""Base framework for AnimalCLEF 2026 Re-Identification experiments.

Provides:
- BaseExperiment class managing metadata, validation splits, embeddings, evaluation,
  artifact saving, and Kaggle submission generation.
- Canonical format enforcement: strictly generates cluster labels as:
  cluster_{dataset_name}_{integer_id}
- Unified CLI supporting:
  python -m experiments.<exp_name> [--submission] [--from-cache] [--output <path>]
- Standalone submission validation:
  python -m experiments.base <path_to_submission_csv>
"""

from __future__ import annotations

import argparse
import json
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from experiments.validator import (
    DATASETS_WITH_LABELS,
    DEFAULT_SPECIES_MODELS,
    EMBEDDINGS_DIR,
    PROJECT_ROOT,
    RUNS_DIR,
    SPECIES_DIR_MAP,
    evaluate,
    get_gallery_embeddings,
    get_or_create_split,
    get_query_embeddings,
    load_embeddings,
    load_metadata,
    log_experiment,
    save_run_artifacts,
)

SAMPLE_SUBMISSION_PATH = PROJECT_ROOT / "data" / "sample_submission.csv"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"
TEST_DATASETS = [
    "LynxID2025",
    "SalamanderID2025",
    "SeaTurtleID2022",
    "TexasHornedLizards",
]
CLUSTER_LABEL_REGEX = re.compile(r"^cluster_[A-Za-z0-9]+_\d+$")


# ---------------------------------------------------------------------------
# Formatting & Validation Helpers
# ---------------------------------------------------------------------------


def format_cluster_labels(
    dataset_name: str,
    raw_labels: list[Any] | np.ndarray,
) -> list[str]:
    """Map arbitrary cluster labels to canonical format cluster_{dataset}_{int_id}.

    Ensures that identical raw labels (strings, integers, or tuples) receive the
    exact same canonical integer identifier, strictly following competition rules:
    - cluster_LynxID2025_{idx}
    - cluster_SalamanderID2025_{idx}
    - cluster_SeaTurtleID2022_{idx}
    - cluster_TexasHornedLizards_{idx}

    Args:
        dataset_name: Dataset identifier.
        raw_labels: 1D array or list of arbitrary cluster assignments.

    Returns:
        List of formatted strings matching '^cluster_[A-Za-z0-9]+_\\d+$'.
    """
    unique_mapping: dict[Any, int] = {}
    formatted: list[str] = []
    current_id = 0

    for lbl in raw_labels:
        if lbl not in unique_mapping:
            unique_mapping[lbl] = current_id
            current_id += 1
        formatted.append(f"cluster_{dataset_name}_{unique_mapping[lbl]}")

    return formatted


def validate_submission_file(file_path: str | Path) -> pd.DataFrame:
    """Validate an existing submission CSV file against competition specifications.

    Args:
        file_path: Path to the submission CSV file.

    Returns:
        Loaded and verified pandas DataFrame.

    Raises:
        FileNotFoundError: If the file or sample_submission.csv does not exist.
        ValueError: If row count, columns, missing values, or label formats fail checks.
    """
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Submission file not found: {path}")

    if not SAMPLE_SUBMISSION_PATH.exists():
        raise FileNotFoundError(f"Reference sample submission not found: {SAMPLE_SUBMISSION_PATH}")

    df = pd.read_csv(path)
    sample_sub = pd.read_csv(SAMPLE_SUBMISSION_PATH)

    # 1. Column names check
    expected_cols = ["image_id", "cluster"]
    if list(df.columns) != expected_cols:
        raise ValueError(f"Invalid columns: expected {expected_cols}, got {list(df.columns)}")

    # 2. Row count check
    if len(df) != len(sample_sub):
        raise ValueError(f"Row count mismatch: expected {len(sample_sub)}, got {len(df)}")

    # 3. ID alignment check
    df_ids = df["image_id"].astype(str).tolist()
    sample_ids = sample_sub["image_id"].astype(str).tolist()
    if df_ids != sample_ids:
        raise ValueError("image_id sequence does not exactly match sample_submission.csv")

    # 4. Missing values check
    if df["cluster"].isna().any():
        missing_count = int(df["cluster"].isna().sum())
        raise ValueError(f"Submission contains {missing_count} NaN/null cluster values")

    # 5. Regex format check
    invalid_mask = ~df["cluster"].astype(str).str.match(CLUSTER_LABEL_REGEX)
    if invalid_mask.any():
        bad_examples = df.loc[invalid_mask, "cluster"].head(5).tolist()
        raise ValueError(
            f"Found {int(invalid_mask.sum())} invalid cluster labels not matching "
            f"regex '^cluster_[A-Za-z0-9]+_\\d+$': {bad_examples}"
        )

    print(f"[success] Submission verified: {path.name}")
    print(f"  Rows: {len(df)}")
    print(f"  Unique clusters: {df['cluster'].nunique()}")
    return df


# ---------------------------------------------------------------------------
# Base Experiment Class
# ---------------------------------------------------------------------------


class BaseExperiment(ABC):
    """Abstract base class for AnimalCLEF re-ID experiments."""

    exp_id: str
    method_name: str
    features_description: str = "MegaDescriptor-L-384 / MiewID-MSv3"

    def __init__(self) -> None:
        self.metadata = load_metadata()
        self.val_splits = get_or_create_split(self.metadata)
        self.meta_indexed = pd.read_csv(PROJECT_ROOT / "data" / "metadata.csv").set_index("image_id")

    # -----------------------------------------------------------------------
    # Embedding Loaders
    # -----------------------------------------------------------------------

    def load_train_features(
        self,
        dataset_name: str,
        model: str | None = None,
        crop_mode: str = "original",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load full training set features, image IDs, and identity labels."""
        return load_embeddings(dataset_name, split="train", model=model, crop_mode=crop_mode)

    def load_test_features(
        self,
        dataset_name: str,
        model: str | None = None,
        crop_mode: str = "original",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Load test set features and image IDs."""
        selected_model = model or DEFAULT_SPECIES_MODELS.get(dataset_name, "megadescriptor")
        species_dir = SPECIES_DIR_MAP.get(dataset_name, dataset_name.lower())

        primary = EMBEDDINGS_DIR / species_dir / crop_mode / f"test_{selected_model}.npz"
        fallback = EMBEDDINGS_DIR / species_dir / "original" / f"test_{selected_model}.npz"

        target = primary if primary.exists() else fallback
        if not target.exists():
            # Graceful fallback to megadescriptor if miewid file is not yet copied
            legacy_fallback = EMBEDDINGS_DIR / species_dir / "original" / "test_megadescriptor.npz"
            if selected_model == "miewid" and legacy_fallback.exists():
                print(f"[warn] {target.name} not yet found. Temporarily using {legacy_fallback.name}.")
                target = legacy_fallback
            else:
                raise FileNotFoundError(f"Missing test embeddings at {target}")

        data = np.load(target, allow_pickle=True)
        return data["embeddings"], data["image_ids"]

    def get_gallery(
        self,
        dataset_name: str,
        model: str | None = None,
        crop_mode: str = "original",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get gallery features, image IDs, and labels for validation."""
        return get_gallery_embeddings(
            dataset_name, self.val_splits[dataset_name], model=model, crop_mode=crop_mode
        )

    def get_query(
        self,
        dataset_name: str,
        model: str | None = None,
        crop_mode: str = "original",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get query features, image IDs, and labels for validation."""
        return get_query_embeddings(
            dataset_name, self.val_splits[dataset_name], model=model, crop_mode=crop_mode
        )

    # -----------------------------------------------------------------------
    # Abstract Methods to Implement
    # -----------------------------------------------------------------------

    @abstractmethod
    def run_validation(self) -> tuple[dict[str, Any], dict[str, float], dict[str, Any], str]:
        """Run validation, tune parameters, and evaluate on query set.

        Returns:
            Tuple of (predictions_dict, scores_dict, params_dict, notes_string).
        """
        pass

    @abstractmethod
    def predict_test(
        self,
        params: dict[str, Any],
    ) -> dict[str, tuple[np.ndarray, list[Any] | np.ndarray]]:
        """Run test inference using tuned parameters.

        Args:
            params: Dictionary of parameters from validation.

        Returns:
            Dict mapping dataset_name -> (test_image_ids, raw_or_formatted_cluster_labels).
        """
        pass

    @property
    def short_exp_id(self) -> str:
        """Extract canonical short identifier (e.g. 'exp01' from 'exp01_baseline_dbscan')."""
        match = re.match(r"^(exp\d+)", self.exp_id)
        return match.group(1) if match else self.exp_id

    # -----------------------------------------------------------------------
    # Submission Generation
    # -----------------------------------------------------------------------

    def create_submission(
        self,
        test_predictions: dict[str, tuple[np.ndarray, list[Any] | np.ndarray]],
        output_path: str | Path | None = None,
    ) -> pd.DataFrame:
        """Create, format-validate, and save a Kaggle competition submission CSV.

        Guarantees:
        - Strict canonical formatting: 'cluster_{dataset}_{int_id}'.
        - 1-to-1 row alignment with sample_submission.csv (2409 rows).
        - 0 missing or NaN values.
        - Correct image_id order.

        Args:
            test_predictions: Mapping of dataset_name -> (image_ids, labels).
            output_path: Destination path. Defaults to 'submissions/submission_{short_exp_id}.csv'.

        Returns:
            Validated submission DataFrame.
        """
        if output_path is None:
            SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)
            out_file = SUBMISSIONS_DIR / f"submission_{self.short_exp_id}.csv"
        else:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)

        results_list: list[pd.DataFrame] = []

        for dataset_name in TEST_DATASETS:
            if dataset_name not in test_predictions:
                raise KeyError(f"Missing predictions for dataset: {dataset_name}")

            img_ids, raw_labels = test_predictions[dataset_name]
            formatted_labels = format_cluster_labels(dataset_name, raw_labels)

            df_ds = pd.DataFrame({
                "image_id": np.asarray(img_ids).astype(str),
                "cluster": formatted_labels,
            })
            results_list.append(df_ds)

        all_preds = pd.concat(results_list, ignore_index=True)

        if not SAMPLE_SUBMISSION_PATH.exists():
            raise FileNotFoundError(f"Missing sample_submission at {SAMPLE_SUBMISSION_PATH}")

        sample_sub = pd.read_csv(SAMPLE_SUBMISSION_PATH)
        sample_sub["image_id"] = sample_sub["image_id"].astype(str)

        submission = sample_sub[["image_id"]].merge(all_preds, on="image_id", how="left")

        # Quality Checks
        if len(submission) != len(sample_sub):
            raise ValueError(
                f"Row count mismatch: expected {len(sample_sub)}, got {len(submission)}"
            )

        if submission["cluster"].isna().any():
            missing_count = int(submission["cluster"].isna().sum())
            raise ValueError(f"Submission contains {missing_count} unassigned image_ids!")

        # Strict regex check
        invalid_format = ~submission["cluster"].str.match(CLUSTER_LABEL_REGEX)
        if invalid_format.any():
            invalid_sample = submission.loc[invalid_format, "cluster"].head(5).tolist()
            raise ValueError(
                f"Submission cluster labels do not match canonical regex "
                f"'^cluster_[A-Za-z0-9]+_\\d+$': {invalid_sample}"
            )

        submission.to_csv(out_file, index=False)
        print(f"\n[success] Validated submission saved to: {out_file.resolve()}")
        print(f"Total rows: {len(submission)}, Columns: {list(submission.columns)}")
        print("\nFirst 5 rows:")
        print(submission.head())

        return submission

    def generate_submission_from_cache(
        self,
        output_path: str | Path | None = None,
    ) -> pd.DataFrame:
        """Generate submission directly using saved parameters from runs/<exp_id>/config.json."""
        config_path = RUNS_DIR / self.exp_id / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(
                f"No cached run configuration found at {config_path}. "
                f"Run the experiment with --submission to perform validation first."
            )

        print(f"Loading cached parameters from {config_path}...")
        with open(config_path, "r", encoding="utf-8") as f:
            saved_run = json.load(f)
        params = saved_run.get("params", {})

        print(f"Running test set inference for {self.exp_id}...")
        test_preds = self.predict_test(params)
        return self.create_submission(test_preds, output_path=output_path)

    # -----------------------------------------------------------------------
    # Execution & CLI
    # -----------------------------------------------------------------------

    def execute(
        self,
        generate_sub: bool = False,
        output_path: str | Path | None = None,
        extra_artifacts: dict[str, Any] | None = None,
    ) -> tuple[dict[str, float], pd.DataFrame | None]:
        """Execute full experiment lifecycle: validation, logging, and optional submission."""
        predictions, scores, params, notes = self.run_validation()

        # Log to central summary
        log_experiment(
            exp_id=self.exp_id,
            method=self.method_name,
            features=self.features_description,
            params=params,
            scores=scores,
            notes=notes,
        )

        # Save run artifacts
        save_run_artifacts(
            exp_id=self.exp_id,
            predictions=predictions,
            scores=scores,
            params=params,
            notes=notes,
            extra=extra_artifacts,
        )

        sub_df: pd.DataFrame | None = None
        if generate_sub:
            print("\n" + "=" * 60)
            print(f"Generating competition submission for {self.exp_id}...")
            print("=" * 60)
            test_preds = self.predict_test(params)
            sub_df = self.create_submission(test_preds, output_path=output_path)

        return scores, sub_df

    def cli(self) -> None:
        """Standard command-line interface for the experiment."""
        parser = argparse.ArgumentParser(description=f"Run experiment {self.exp_id}.")
        parser.add_argument(
            "--submission",
            action="store_true",
            help="Generate competition submission CSV after validation",
        )
        parser.add_argument(
            "--from-cache",
            action="store_true",
            help="Generate submission directly from runs/<exp_id>/config.json without re-running validation",
        )
        parser.add_argument(
            "--output",
            type=str,
            default=None,
            help=f"Custom output path for submission CSV (default: submissions/submission_{self.short_exp_id}.csv)",
        )
        args = parser.parse_args()

        if args.from_cache:
            self.generate_submission_from_cache(output_path=args.output)
        else:
            self.execute(generate_sub=args.submission, output_path=args.output)


# ---------------------------------------------------------------------------
# Standalone CLI for Submission Validation
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an AnimalCLEF submission CSV file.")
    parser.add_argument(
        "submission_file",
        type=str,
        help="Path to CSV submission file to validate",
    )
    args = parser.parse_args()
    validate_submission_file(args.submission_file)


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# Standalone CLI for Submission Validation
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an AnimalCLEF submission CSV file.")
    parser.add_argument(
        "submission_file",
        type=str,
        help="Path to CSV submission file to validate",
    )
    args = parser.parse_args()
    validate_submission_file(args.submission_file)


if __name__ == "__main__":
    main()

