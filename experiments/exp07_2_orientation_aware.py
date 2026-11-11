"""Experiment 07.2: Orientation-Aware Re-ID on Cropped *_l2 Embeddings.

Runs the exact same orientation-constrained Lookup + Discovery pipeline as
Experiment 07.1, using cropped pre-normalized L2 embeddings for Lynx and
Salamander while keeping SeaTurtleID2022 and TexasHornedLizards on original
embeddings (with lizard discovery threshold 0.29) and pulling peak discovery
thresholds from Experiment 03.2 (`runs/exp03_2_agglomerative`):
- LynxID2025: cropped (`miewid_l2`)
- SalamanderID2025: cropped (`megadescriptor_l2`)
- SeaTurtleID2022: original (`megadescriptor_l2`)
- TexasHornedLizards: original (`miewid_l2`, threshold=0.29)

CLI usage:
    python -m experiments.exp07_2_orientation_aware [--submission] [--from-cache]
"""

from __future__ import annotations

from typing import Any

import numpy as np

from experiments.base import TEST_DATASETS
from experiments.exp07_1_orientation_aware import Experiment07_1, SPECIES_L2_MODELS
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
# Experiment Class Implementation
# ---------------------------------------------------------------------------


class Experiment07_2(Experiment07_1):
    """Experiment 07.2: Orientation-Aware Re-ID with cropped L2 embeddings & Peak Exp03.2."""

    exp_id = "exp07_2_orientation_aware"
    method_name = "Orientation-Aware Two-Phase (Peak Exp03.2, cropped _l2)"
    features_description = (
        "MegaDescriptor-L-384 / MiewID-MSv3 "
        "(cropped _l2; original SeaTurtleID2022 & TexasHornedLizards)"
    )
    crop_mode_per_species: dict[str, str] = dict(CROP_MODE_PER_SPECIES)
    lizard_threshold: float = LIZARD_THRESHOLD
    discovery_source_exp_id: str = "exp03_2_agglomerative"
    run_header: str = (
        "AnimalCLEF 2026 — Experiment 07.2: Orientation-Aware Re-ID (Peak Exp03.2, cropped _l2)"
    )
    run_notes: str = (
        "Orientation-aware two-phase pipeline using cropped pre-normalized *_l2 embeddings "
        "(original SeaTurtleID2022 and TexasHornedLizards, lizard thresh=0.29) and peak "
        "discovery thresholds from exp03_2. Cross-orientation matching is masked in Lookup."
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
        return "exp07_2"

    def run_validation(
        self,
    ) -> tuple[dict[int, str], dict[str, float], dict[str, Any], str]:
        """Run orientation-aware tuning using cropped/original embeddings."""
        predictions, scores, params, notes = super().run_validation()
        params["crop_mode_per_species"] = dict(self.crop_mode_per_species)
        params["discovery_source"] = self.discovery_source_exp_id
        params.setdefault("discovery_thresholds", {})["TexasHornedLizards"] = (
            self.lizard_threshold
        )
        return predictions, scores, params, notes

    def predict_test(
        self,
        params: dict[str, Any],
    ) -> dict[str, tuple[np.ndarray, list[Any] | np.ndarray]]:
        """Run test inference enforcing the configured lizard discovery threshold."""
        patched = dict(params)
        disc_threshs = dict(patched.get("discovery_thresholds", {}))
        disc_threshs["TexasHornedLizards"] = self.lizard_threshold
        patched["discovery_thresholds"] = disc_threshs
        return super().predict_test(patched)


def main() -> None:
    """CLI entrypoint."""
    Experiment07_2().cli()


if __name__ == "__main__":
    main()
