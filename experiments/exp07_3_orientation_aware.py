"""Experiment 07.3: Orientation-Aware Re-ID on Masked *_l2 Embeddings.

Runs the exact same orientation-constrained Lookup + Discovery pipeline as
Experiment 07.1 / 07.2, using grey-masked pre-normalized L2 embeddings for Lynx
and Salamander while keeping SeaTurtleID2022 and TexasHornedLizards on original
embeddings (with lizard discovery threshold 0.29) and pulling peak discovery
thresholds from Experiment 03.3 (`runs/exp03_3_agglomerative`):
- LynxID2025: masked (`miewid_l2`)
- SalamanderID2025: masked (`megadescriptor_l2`)
- SeaTurtleID2022: original (`megadescriptor_l2`)
- TexasHornedLizards: original (`miewid_l2`, threshold=0.29)

CLI usage:
    python -m experiments.exp07_3_orientation_aware [--submission] [--from-cache]
"""

from __future__ import annotations

from experiments.exp07_2_orientation_aware import Experiment07_2

# ---------------------------------------------------------------------------
# Per-Species Embedding Crop Mode Configuration
# ---------------------------------------------------------------------------

CROP_MODE_PER_SPECIES: dict[str, str] = {
    "LynxID2025": "masked",
    "SalamanderID2025": "masked",
    "SeaTurtleID2022": "original",
    "TexasHornedLizards": "original",
}


# ---------------------------------------------------------------------------
# Experiment Class Implementation
# ---------------------------------------------------------------------------


class Experiment07_3(Experiment07_2):
    """Experiment 07.3: Orientation-Aware Re-ID with masked L2 embeddings & Peak Exp03.3."""

    exp_id = "exp07_3_orientation_aware"
    method_name = "Orientation-Aware Two-Phase (Peak Exp03.3, masked _l2)"
    features_description = (
        "MegaDescriptor-L-384 / MiewID-MSv3 "
        "(masked _l2; original SeaTurtleID2022 & TexasHornedLizards)"
    )
    crop_mode_per_species: dict[str, str] = dict(CROP_MODE_PER_SPECIES)
    discovery_source_exp_id: str = "exp03_3_agglomerative"
    run_header: str = (
        "AnimalCLEF 2026 — Experiment 07.3: Orientation-Aware Re-ID (Peak Exp03.3, masked _l2)"
    )
    run_notes: str = (
        "Orientation-aware two-phase pipeline using masked pre-normalized *_l2 embeddings "
        "(original SeaTurtleID2022 and TexasHornedLizards, lizard thresh=0.29) and peak "
        "discovery thresholds from exp03_3. Cross-orientation matching is masked in Lookup."
    )

    @property
    def short_exp_id(self) -> str:
        """Return canonical short experiment ID for file naming."""
        return "exp07_3"


def main() -> None:
    """CLI entrypoint."""
    Experiment07_3().cli()


if __name__ == "__main__":
    main()
