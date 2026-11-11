"""Experiment 07.1: Orientation-Aware Re-ID (Without Model Fusion).

Builds upon Experiment 07 with key improvements:
1. Direct loading of precomputed L2-normalized embeddings (*_l2.npz).
2. Discovery phase clustering uses peak distance thresholds from exp03_1:
   - LynxID2025: 0.640 (linkage='average')
   - SalamanderID2025: 0.240 / orientation-split (linkage='complete')
   - SeaTurtleID2022: 0.640 (linkage='average')
   - TexasHornedLizards: 0.350 (linkage='average')
3. Orientation-constrained Lookup with 1-NN cosine similarity and margin test.
4. Generates validated submissions:
   python -m experiments.exp07_1_orientation_aware [--submission] [--from-cache]
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score

from experiments.base import BaseExperiment, TEST_DATASETS
from experiments.validator import (
    DATASETS_WITH_LABELS,
    DEFAULT_SPECIES_MODELS,
    RUNS_DIR,
    evaluate,
)

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------

EXP_ID = "exp07_1_orientation_aware"

SPECIES_L2_MODELS: dict[str, str] = {
    species: f"{base_model}_l2"
    for species, base_model in DEFAULT_SPECIES_MODELS.items()
}

# Lookup tuning grids
TAU_GRIDS: dict[str, np.ndarray] = {
    "LynxID2025": np.linspace(0.58, 0.70, 13),
    "SalamanderID2025": np.linspace(0.76, 0.88, 13),
    "SeaTurtleID2022": np.linspace(0.85, 1.00, 16),
}
MARGIN_GRID: list[float] = [0.00, 0.01, 0.015, 0.02, 0.03]

# Peak Discovery thresholds & linkages from exp03_1
DEFAULT_DISCOVERY_THRESHOLDS: dict[str, Any] = {
    "LynxID2025": 0.64,
    "SalamanderID2025": {"top": 0.25, "right": 0.23, "default": 0.24},
    "SeaTurtleID2022": 0.64,
    "TexasHornedLizards": 0.29,
}

DEFAULT_DISCOVERY_LINKAGES: dict[str, str] = {
    "LynxID2025": "average",
    "SalamanderID2025": "complete",
    "SeaTurtleID2022": "average",
    "TexasHornedLizards": "average",
}


def load_exp03_1_peak_configs(
    source_exp_id: str = "exp03_1_agglomerative",
) -> tuple[dict[str, Any], dict[str, str]]:
    """Loads peak threshold and linkage configurations from an exp03 run artifact."""
    config_path = RUNS_DIR / source_exp_id / "config.json"
    disc_threshs = {
        k: (dict(v) if isinstance(v, dict) else v)
        for k, v in DEFAULT_DISCOVERY_THRESHOLDS.items()
    }
    disc_linkages = dict(DEFAULT_DISCOVERY_LINKAGES)

    if config_path.exists():
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            params = data.get("params", {})
            tuned_threshs = params.get("threshold_per_species", {})
            tuned_linkages = params.get("linkage_per_species", {})

            for sp, th in tuned_threshs.items():
                if sp == "SalamanderID2025" and isinstance(disc_threshs[sp], dict):
                    disc_threshs[sp]["default"] = float(th)
                else:
                    disc_threshs[sp] = float(th)

            for sp, link in tuned_linkages.items():
                disc_linkages[sp] = str(link)

            print(f"[info] Loaded peak discovery parameters from {config_path}")
        except Exception as e:
            print(f"[warn] Failed to read {config_path}: {e}. Using default peak thresholds.")

    return disc_threshs, disc_linkages


# ---------------------------------------------------------------------------
# Orientation & Two-Phase Helpers
# ---------------------------------------------------------------------------


def build_orientation_compatibility_mask(
    query_orientations: np.ndarray,
    gallery_orientations: np.ndarray,
) -> np.ndarray:
    """Build boolean compatibility mask between query and gallery orientations."""
    q_str = np.where(pd.isna(query_orientations), "unknown", query_orientations.astype(str))
    g_str = np.where(pd.isna(gallery_orientations), "unknown", gallery_orientations.astype(str))
    match = q_str[:, None] == g_str[None, :]
    wildcard = (q_str[:, None] == "unknown") | (g_str[None, :] == "unknown")
    return match | wildcard


def compute_orientation_masked_margins(
    sim_matrix: np.ndarray,
    compat_mask: np.ndarray,
    gallery_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute s1, s2, margin, and best identity with orientation masking."""
    masked_sim = np.where(compat_mask, sim_matrix, -1.0)
    unique_ids = np.unique(gallery_labels)
    n_unique = len(unique_ids)

    sim_per_id = np.zeros((sim_matrix.shape[0], n_unique), dtype=np.float32)
    for i, uid in enumerate(unique_ids):
        mask = gallery_labels == uid
        sim_per_id[:, i] = np.max(masked_sim[:, mask], axis=1)

    if n_unique >= 2:
        part = np.partition(-sim_per_id, 1, axis=1)
        s1 = -part[:, 0]
        s2 = -part[:, 1]
    else:
        s1 = sim_per_id[:, 0]
        s2 = np.zeros_like(s1)

    best_idx = np.argmax(sim_per_id, axis=1)
    best_labels = unique_ids[best_idx]
    margin = s1 - s2

    return s1, s2, margin, best_labels


def predict_orientation_two_stage(
    s1: np.ndarray,
    margin: np.ndarray,
    best_labels: np.ndarray,
    tau_lookup: float,
    delta_margin: float,
    dist_matrix_q: np.ndarray,
    query_orientations: np.ndarray,
    dataset_name: str,
    disc_threshold: Any,
    disc_linkage: str = "average",
) -> tuple[np.ndarray, np.ndarray]:
    """Execute orientation-aware Lookup + Discovery clustering."""
    n_query = len(s1)
    matched_mask = (s1 >= tau_lookup) & (margin >= delta_margin)
    labels = np.empty(n_query, dtype=object)

    if np.any(matched_mask):
        prefix = f"known_{dataset_name}_"
        labels[matched_mask] = [f"{prefix}{lbl}" for lbl in best_labels[matched_mask]]

    unmatched_indices = np.where(~matched_mask)[0]
    n_unmatched = len(unmatched_indices)

    if n_unmatched > 0:
        if dataset_name == "SalamanderID2025" and isinstance(disc_threshold, dict):
            unm_orient = query_orientations[unmatched_indices]
            th_top = float(disc_threshold.get("top", 0.25))
            th_right = float(disc_threshold.get("right", 0.23))
            th_default = float(disc_threshold.get("default", 0.24))

            top_idx = unmatched_indices[unm_orient == "top"]
            right_idx = unmatched_indices[unm_orient == "right"]
            other_idx = unmatched_indices[(unm_orient != "top") & (unm_orient != "right")]

            if len(top_idx) > 1:
                sub_d = dist_matrix_q[np.ix_(top_idx, top_idx)]
                disc = AgglomerativeClustering(
                    metric="precomputed",
                    linkage=disc_linkage,
                    distance_threshold=th_top,
                    n_clusters=None,
                ).fit_predict(sub_d)
                labels[top_idx] = [f"disc_{dataset_name}_top_{d}" for d in disc]
            elif len(top_idx) == 1:
                labels[top_idx] = [f"disc_{dataset_name}_top_0"]

            if len(right_idx) > 1:
                sub_d = dist_matrix_q[np.ix_(right_idx, right_idx)]
                disc = AgglomerativeClustering(
                    metric="precomputed",
                    linkage=disc_linkage,
                    distance_threshold=th_right,
                    n_clusters=None,
                ).fit_predict(sub_d)
                labels[right_idx] = [f"disc_{dataset_name}_right_{d}" for d in disc]
            elif len(right_idx) == 1:
                labels[right_idx] = [f"disc_{dataset_name}_right_0"]

            if len(other_idx) > 1:
                sub_d = dist_matrix_q[np.ix_(other_idx, other_idx)]
                disc = AgglomerativeClustering(
                    metric="precomputed",
                    linkage=disc_linkage,
                    distance_threshold=th_default,
                    n_clusters=None,
                ).fit_predict(sub_d)
                labels[other_idx] = [f"disc_{dataset_name}_other_{d}" for d in disc]
            elif len(other_idx) == 1:
                labels[other_idx] = [f"disc_{dataset_name}_other_0"]

        else:
            th_val = float(disc_threshold)
            sub_d = dist_matrix_q[np.ix_(unmatched_indices, unmatched_indices)]
            if n_unmatched == 1:
                labels[unmatched_indices] = [f"disc_{dataset_name}_0"]
            else:
                model = AgglomerativeClustering(
                    metric="precomputed",
                    linkage=disc_linkage,
                    distance_threshold=th_val,
                    n_clusters=None,
                )
                disc = model.fit_predict(sub_d)
                labels[unmatched_indices] = [f"disc_{dataset_name}_{d}" for d in disc]

    return labels, matched_mask


# ---------------------------------------------------------------------------
# Experiment Class Implementation
# ---------------------------------------------------------------------------


class Experiment07_1(BaseExperiment):
    """Experiment 07.1: Orientation-Aware Re-ID with L2 Embeddings & Peak Exp03.1."""

    exp_id = EXP_ID
    method_name = "Orientation-Aware Two-Phase (Peak Exp03.1, _l2)"
    features_description = "MegaDescriptor-L-384 / MiewID-MSv3 (_l2)"
    default_crop_mode: str = "original"
    crop_mode_per_species: dict[str, str] = {}
    discovery_source_exp_id: str = "exp03_1_agglomerative"
    run_header: str = "AnimalCLEF 2026 — Experiment 07.1: Orientation-Aware Re-ID (Peak Exp03.1, _l2)"
    run_notes: str = (
        "Orientation-aware two-phase pipeline using pre-normalized *_l2 embeddings and "
        "peak discovery thresholds from exp03_1. Cross-orientation matching is masked in Lookup."
    )

    @property
    def short_exp_id(self) -> str:
        """Returns canonical short experiment ID for file naming."""
        return "exp07_1"

    def get_crop_mode(self, dataset_name: str) -> str:
        """Return configured embedding crop mode for a dataset."""
        return self.crop_mode_per_species.get(dataset_name, self.default_crop_mode)

    def run_validation(
        self,
    ) -> tuple[dict[int, str], dict[str, float], dict[str, Any], str]:
        """Runs validation grid sweep over tau and delta with peak discovery thresholds."""
        print("=" * 75)
        print(self.run_header)
        print("=" * 75)

        disc_thresholds, disc_linkages = load_exp03_1_peak_configs(self.discovery_source_exp_id)
        print(f"Discovery thresholds : {disc_thresholds}")
        print(f"Discovery linkages   : {disc_linkages}")

        predictions: dict[int, str] = {}
        best_configs: dict[str, dict[str, float]] = {}
        stats_per_species: dict[str, dict[str, Any]] = {}
        grid_results: dict[str, list[dict[str, Any]]] = {}

        for dataset_name in DATASETS_WITH_LABELS:
            crop_mode = self.get_crop_mode(dataset_name)
            print(f"\n--- Tuning {dataset_name} [{crop_mode}] ---")
            l2_model = SPECIES_L2_MODELS.get(dataset_name, "megadescriptor_l2")
            g_emb, g_ids, g_lbls = self.get_gallery(
                dataset_name, model=l2_model, crop_mode=crop_mode
            )
            q_emb, q_ids, q_lbls = self.get_query(
                dataset_name, model=l2_model, crop_mode=crop_mode
            )

            disc_thresh = disc_thresholds[dataset_name]
            disc_link = disc_linkages.get(dataset_name, "average")

            q_orient = self.meta_indexed.loc[q_ids, "orientation"].values
            g_orient = self.meta_indexed.loc[g_ids, "orientation"].values

            compat_mask = build_orientation_compatibility_mask(q_orient, g_orient)

            # Cosine similarity on pre-normalized L2 embeddings
            sim_gallery = q_emb @ g_emb.T
            sim_query = q_emb @ q_emb.T
            dist_query = np.clip(1.0 - sim_query, 0.0, 2.0)
            np.fill_diagonal(dist_query, 0.0)

            s1, s2, margins, best_labels = compute_orientation_masked_margins(
                sim_matrix=sim_gallery,
                compat_mask=compat_mask,
                gallery_labels=g_lbls,
            )

            best_ari = -1.0
            best_tau = float(TAU_GRIDS[dataset_name][0])
            best_delta = 0.0
            best_matched = 0
            best_acc = 0.0
            ds_records: list[dict[str, Any]] = []

            for tau in TAU_GRIDS[dataset_name]:
                for delta in MARGIN_GRID:
                    preds, mask = predict_orientation_two_stage(
                        s1=s1,
                        margin=margins,
                        best_labels=best_labels,
                        tau_lookup=float(tau),
                        delta_margin=float(delta),
                        dist_matrix_q=dist_query,
                        query_orientations=q_orient,
                        dataset_name=dataset_name,
                        disc_threshold=disc_thresh,
                        disc_linkage=disc_link,
                    )
                    ari = float(adjusted_rand_score(q_lbls, preds))
                    n_m = int(np.sum(mask))
                    acc = (
                        float(np.mean(best_labels[mask] == q_lbls[mask]))
                        if n_m > 0
                        else 0.0
                    )

                    ds_records.append({
                        "tau": round(float(tau), 3),
                        "delta": round(float(delta), 3),
                        "matched": n_m,
                        "accuracy": round(acc, 4),
                        "ari": round(ari, 6),
                    })

                    if ari > best_ari:
                        best_ari = ari
                        best_tau = float(tau)
                        best_delta = float(delta)
                        best_matched = n_m
                        best_acc = acc

            grid_results[dataset_name] = ds_records
            best_configs[dataset_name] = {
                "tau_lookup": round(best_tau, 3),
                "delta_margin": round(best_delta, 3),
            }

            final_preds, _ = predict_orientation_two_stage(
                s1=s1,
                margin=margins,
                best_labels=best_labels,
                tau_lookup=best_tau,
                delta_margin=best_delta,
                dist_matrix_q=dist_query,
                query_orientations=q_orient,
                dataset_name=dataset_name,
                disc_threshold=disc_thresh,
                disc_linkage=disc_link,
            )

            for img_id, pred_label in zip(q_ids, final_preds):
                predictions[int(img_id)] = pred_label

            print(
                f"  Tuned (tau, delta)         : tau={best_tau:.3f}, delta={best_delta:.3f} -> ARI={best_ari:.4f} "
                f"({best_matched} matched, {best_acc:.1%} acc)"
            )

            stats_per_species[dataset_name] = {
                "best_tau": round(best_tau, 3),
                "best_delta": round(best_delta, 3),
                "n_matched": best_matched,
                "lookup_precision": round(best_acc, 4),
                "ari": round(best_ari, 6),
            }

        scores = evaluate(predictions, self.val_splits, self.metadata)

        params: dict[str, Any] = {
            "best_configs_per_species": best_configs,
            "discovery_thresholds": disc_thresholds,
            "discovery_linkages": disc_linkages,
            "species_stats": stats_per_species,
            "embeddings_source": "precomputed *_l2.npz",
        }

        print("\n" + "=" * 75)
        print(f"EXPERIMENT SUMMARY: {self.exp_id}")
        print(f"Scores: {scores}")
        print(f"Tuned (tau, delta) per species: {best_configs}")
        print("=" * 75 + "\n")

        return predictions, scores, params, self.run_notes

    def predict_test(
        self,
        params: dict[str, Any],
    ) -> dict[str, tuple[np.ndarray, list[Any] | np.ndarray]]:
        """Run test set inference using the validated parameters."""
        best_configs = params.get("best_configs_per_species", {})
        disc_thresholds = params.get("discovery_thresholds", DEFAULT_DISCOVERY_THRESHOLDS)
        disc_linkages = params.get("discovery_linkages", DEFAULT_DISCOVERY_LINKAGES)

        test_preds: dict[str, tuple[np.ndarray, list[Any] | np.ndarray]] = {}

        for dataset_name in TEST_DATASETS:
            l2_model = SPECIES_L2_MODELS.get(dataset_name, "megadescriptor_l2")
            crop_mode = self.get_crop_mode(dataset_name)
            test_features, test_img_ids = self.load_test_features(
                dataset_name, model=l2_model, crop_mode=crop_mode
            )
            test_orients = (
                self.meta_indexed.loc[test_img_ids, "orientation"].values
                if "orientation" in self.meta_indexed.columns
                else np.array(["unknown"] * len(test_img_ids))
            )

            disc_link = disc_linkages.get(dataset_name, "average")

            if dataset_name in DATASETS_WITH_LABELS:
                train_features, train_img_ids, train_labels = self.load_train_features(
                    dataset_name, model=l2_model, crop_mode=crop_mode
                )
                train_orients = self.meta_indexed.loc[train_img_ids, "orientation"].values

                cfg = best_configs.get(dataset_name, {"tau_lookup": 1.0, "delta_margin": 0.0})
                tau = float(cfg.get("tau_lookup", 1.0))
                delta = float(cfg.get("delta_margin", 0.0))

                sim_matrix = test_features @ train_features.T
                dist_test = np.clip(1.0 - (test_features @ test_features.T), 0.0, 2.0)
                np.fill_diagonal(dist_test, 0.0)

                compat_mask = build_orientation_compatibility_mask(test_orients, train_orients)

                s1, s2, margins, best_labels = compute_orientation_masked_margins(
                    sim_matrix=sim_matrix,
                    compat_mask=compat_mask,
                    gallery_labels=train_labels,
                )

                disc_th = disc_thresholds[dataset_name]
                preds, mask = predict_orientation_two_stage(
                    s1=s1,
                    margin=margins,
                    best_labels=best_labels,
                    tau_lookup=tau,
                    delta_margin=delta,
                    dist_matrix_q=dist_test,
                    query_orientations=test_orients,
                    dataset_name=dataset_name,
                    disc_threshold=disc_th,
                    disc_linkage=disc_link,
                )
                print(
                    f"  {dataset_name:20s}: {len(test_img_ids)} test images (mode='{crop_mode}', model='{l2_model}') -> "
                    f"{np.sum(mask)} lookup matches (tau={tau:.2f}, delta={delta:.3f}), "
                    f"{len(test_img_ids) - np.sum(mask)} to discovery ({disc_link})"
                )
            else:
                # TexasHornedLizards -> 100% Discovery
                disc_th = float(disc_thresholds.get(dataset_name, 0.29))
                dist_test = np.clip(1.0 - (test_features @ test_features.T), 0.0, 2.0)
                np.fill_diagonal(dist_test, 0.0)

                model = AgglomerativeClustering(
                    metric="precomputed",
                    linkage=disc_link,
                    distance_threshold=disc_th,
                    n_clusters=None,
                )
                disc_labels = model.fit_predict(dist_test)
                preds = [f"disc_{dataset_name}_{d}" for d in disc_labels]
                print(
                    f"  {dataset_name:20s}: {len(test_img_ids)} test images (mode='{crop_mode}', model='{l2_model}') -> "
                    f"100% discovery ({len(np.unique(disc_labels))} clusters, linkage='{disc_link}', thresh={disc_th:.3f})"
                )

            test_preds[dataset_name] = (test_img_ids, preds)

        return test_preds


def main() -> None:
    """CLI entrypoint."""
    Experiment07_1().cli()


if __name__ == "__main__":
    main()

