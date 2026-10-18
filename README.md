# AnimalCLEF 2026 Re-Identification

Repository for the [AnimalCLEF 2026](https://www.kaggle.com/competitions/animal-clef-26-zcu-fav) challenge (individual animal re-identification).

---

## 1. Problem Overview
AnimalCLEF 2026 combines **Lookup + Discovery** across 4 species:
- `LynxID2025` (*Lynx lynx*): Catalog available (Train + Test).
- `SalamanderID2025` (*Salamandra salamandra*): Catalog available (Train + Test).
- `SeaTurtleID2022` (*Caretta caretta*): Catalog available (Train + Test).
- `TexasHornedLizards` (*Phrynosoma cornutum*): **Discovery only** (Test only).

Submissions are evaluated using the **Adjusted Rand Index (ARI)**.

---

## 2. Directory Layout

```text
animalclef/
├── data/
│   └── embeddings/               # Precomputed .npy embedding arrays
│       └── .gitkeep
├── docs/
│   ├── competition_overview.md   # Species, rules, submission format, and ARI metric
│   └── course_schedule.md        # 8-week course schedule & milestones
├── notebooks/                    # EDA and exploratory notebooks
├── src/
│   └── __init__.py               # Base package
├── pyproject.toml                # Pinned dependencies (uv)
├── .gitignore
└── README.md
```

---

## 3. Setup

This project uses [`uv`](https://docs.astral.sh/uv/) with Python 3.10 pin.

```powershell
uv sync
```

