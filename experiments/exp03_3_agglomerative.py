"""Experiment 03.3: Agglomerative Clustering with Masked *_l2 Embeddings.

Runs the exact same validation grid sweep, linkage selection, and peak threshold
inference as Experiment 03.1 / 03.2, using grey-masked pre-normalized L2
embeddings for Lynx and Salamander while keeping SeaTurtleID2022 and
TexasHornedLizards on original embeddings (with threshold 0.29 for lizards):
- LynxID2025: masked (`miewid_l2`)
- SalamanderID2025: masked (`megadescriptor_l2`)
- SeaTurtleID2022: original (`megadescriptor_l2`)
- TexasHornedLizards: original (`miewid_l2`, threshold=0.29)

CLI usage:
    python -m experiments.exp03_3_agglomerative [--submission] [--from-cache]
"""

from __future__ import annotations

from experiments.exp03_2_agglomerative import Experiment03_2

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
# Experiment Class
# ---------------------------------------------------------------------------


class Experiment03_3(Experiment03_2):
    """Experiment 03.3: Agglomerative Clustering on masked *_l2 embeddings."""

    exp_id = "exp03_3_agglomerative"
    method_name = "AgglomerativeClustering (peak threshold, masked _l2 embeddings)"
    features_description = (
        "MegaDescriptor-L-384 / MiewID-MSv3 "
        "(masked _l2; original SeaTurtleID2022 & TexasHornedLizards)"
    )
    crop_mode_per_species: dict[str, str] = dict(CROP_MODE_PER_SPECIES)
    run_notes: str = (
        "AgglomerativeClustering with masked *_l2 embeddings "
        "(SeaTurtleID2022 and TexasHornedLizards use original, lizard thresh=0.29), "
        "peak threshold selection"
    )

    @property
    def short_exp_id(self) -> str:
        """Return canonical short experiment ID for file naming."""
        return "exp03_3"


def main() -> None:
    """CLI entrypoint."""
    Experiment03_3().cli()


if __name__ == "__main__":
    main()
