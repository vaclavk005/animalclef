"""Experiment 03.2: Agglomerative Clustering with Cropped *_l2 Embeddings.

Runs the exact same validation grid sweep, linkage selection, and peak threshold
inference as Experiment 03.1, using cropped pre-normalized L2 embeddings for
Lynx and Salamander while keeping SeaTurtleID2022 and TexasHornedLizards on
original embeddings (with threshold 0.29 for lizards):
- LynxID2025: cropped (`miewid_l2`)
- SalamanderID2025: cropped (`megadescriptor_l2`)
- SeaTurtleID2022: original (`megadescriptor_l2`)
- TexasHornedLizards: original (`miewid_l2`, threshold=0.29)

CLI usage:
    python -m experiments.exp03_2_agglomerative [--submission] [--from-cache]
"""

from __future__ import annotations

from typing import Any

import numpy as np

from experiments.base import TEST_DATASETS
from experiments.exp03_1_agglomerative import Experiment03_1, SPECIES_L2_MODELS
from experiments.validator import verify_configured_embeddings

# ---------------------------------------------------------------------------
# Per-Species Embedding Crop Mode & Zero-Shot Threshold Configuration
# ---------------------------------------------------------------------------

CROP_MODE_PER_SPECIES: dict[str, str] = {
    "LynxID2025": "cropped",
    "SalamanderID2025": "cropped",
    "SeaTurtleID2022": "original",
    "TexasHornedLizards": "original",
}
LIZARD_THRESHOLD: float = 0.29


# ---------------------------------------------------------------------------
# Experiment Class
# ---------------------------------------------------------------------------


class Experiment03_2(Experiment03_1):
    """Experiment 03.2: Agglomerative Clustering on cropped *_l2 embeddings."""

    exp_id = "exp03_2_agglomerative"
    method_name = "AgglomerativeClustering (peak threshold, cropped _l2 embeddings)"
    features_description = (
        "MegaDescriptor-L-384 / MiewID-MSv3 "
        "(cropped _l2; original SeaTurtleID2022 & TexasHornedLizards)"
    )
    crop_mode_per_species: dict[str, str] = dict(CROP_MODE_PER_SPECIES)
    lizard_threshold: float = LIZARD_THRESHOLD
    run_notes: str = (
        "AgglomerativeClustering with cropped *_l2 embeddings "
        "(SeaTurtleID2022 and TexasHornedLizards use original, lizard thresh=0.29), "
        "peak threshold selection"
    )

    def __init__(self) -> None:
        super().__init__()
        verify_configured_embeddings(
            datasets=TEST_DATASETS,
            crop_mode_per_species=self.crop_mode_per_species,
            model_per_species=SPECIES_L2_MODELS,
        )

    @property
    def short_exp_id(self) -> str:
        """Return canonical short experiment ID for file naming."""
        return "exp03_2"

    def run_validation(
        self,
    ) -> tuple[dict[int, str], dict[str, float], dict[str, Any], str]:
        """Run peak-threshold validation sweep using per-species cropped/original embeddings.

        Returns:
            Tuple of (predictions, scores, params, notes).
        """
        predictions, scores, params, _ = super().run_validation()
        params["crop_mode_per_species"] = dict(self.crop_mode_per_species)
        params.setdefault("threshold_per_species", {})["TexasHornedLizards"] = (
            self.lizard_threshold
        )
        return predictions, scores, params, self.run_notes

    def predict_test(
        self,
        params: dict[str, Any],
    ) -> dict[str, tuple[np.ndarray, list[Any] | np.ndarray]]:
        """Run test inference enforcing the configured lizard threshold."""
        patched = dict(params)
        threshs = dict(patched.get("threshold_per_species", {}))
        threshs["TexasHornedLizards"] = self.lizard_threshold
        patched["threshold_per_species"] = threshs
        return super().predict_test(patched)


def main() -> None:
    """CLI entrypoint."""
    Experiment03_2().cli()


if __name__ == "__main__":
    main()
