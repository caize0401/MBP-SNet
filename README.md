# MBP-SNet Research Codebase

Research code for **ship type classification from AIS trajectory data**, centered on **MBP-SNet** (a prototype-based metric-learning architecture) and surrounding experiments. This repository is organized into four tasks that mirror the experimental workflow: data preparation, baseline comparisons, Siamese/prototype model variants, and static-feature baselines.

---

## Overview

| Task | Focus |
|------|--------|
| **Task 1** | Data analysis and preprocessing (CSV/NPZ pipelines, normalization, quality checks, exploratory scripts) |
| **Task 2** | **Comparative baselines** — classical sequence models (TCN, LSTM, CNN, TRM), triplet-style Siamese nets (TN), gradient boosting (LightGBM, CatBoost), and related variants |
| **Task 3** | **MBP-SNet** and **Siamese-network improvements** — prototype learning, hybrid TN–TCN designs, and dated snapshots of the main model (`MBP-SNet`, `MBP-oneP`, `MBP-SNet_v1`, `MBP-SNet_v2`, `TN_TCN`, `TN+CLASS_TCN`, etc.) |
| **Task 4** | **Static (non-sequence) inputs** for ship type prediction — MLP variants (with/without masking) and tree-based models (e.g. LightGBM) |

Each task folder is largely **self-contained**: training scripts, model definitions, and local `README.md` files live inside individual subprojects where applicable.

---

## Repository layout

```
MBP-SNet/
├── task1/          # Analysis & preprocessing utilities
├── task2/          # Baseline models and comparative schemes
├── task3/          # MBP-SNet family and Siamese/triplet extensions
├── task4/          # Static-input classifiers
└── README.md       # This file
```

### Task 1 — Data analysis and preprocessing

Scripts cover AIS ingestion, merging labels, trajectory checks, time-interval normalization, conversion to NPZ, and auxiliary visualization or statistics. Representative entry points include:

- **`preprocess_to_npz.py`** — build NPZ trajectory datasets aligned with ship-type metadata  
- **`normalize_time_interval.py`** — normalize timing features  
- **`analyze_*` / `check_*`** — distributions, record lengths, validation, long-interval ships, etc.

Paths inside scripts often point to local dataset roots; **update `--data_dir` / file paths** before running on your machine.

### Task 2 — Comparative model schemes

Subfolders implement training and evaluation pipelines for different modeling families, for example:

- **Sequence deep models:** `TCN`, `TCN-multi-scale`, `LSTM`, `CNN`, `TRM`  
- **Triplet / embedding:** `TN`, `TN_to_class`  
- ** Gradient boosting:** `LightGBM`, `CatBoost`

Most projects expose `train.py` / `test.py` (see each folder’s `README.md` or inline comments). Typical inputs are **NPZ** trajectory files with fixed-length sequences and per-MMSI splits to limit leakage.

### Task 3 — MBP-SNet and Siamese-network improvements

This task hosts **prototype-based metric learning (MBP-SNet)** and **ablations / hybrids**:

- **`MBP-SNet`**, **`MBP-SNet(0128)`**, **`MBP-SNet(0129)`**, **`MBP-oneP`** — evolution of the main architecture, losses, and prototype heads (see each directory’s Chinese or English notes where present).  
- **`TN_TCN`** — simplified triplet network with a TCN backbone and standard triplet loss.  
- **`TN+CLASS_TCN`** — TN–TCN variants combining classification-oriented objectives (see local README).

Subfolder **README** files document architecture differences (e.g. parallel TCN + attention vs. serial stacks, weighted prototype distances).

### Task 4 — Static data input for ship type prediction

Designed for **tabular / aggregated features** rather than full trajectories:

- **`MLP`**, **`MLP_mask`**, **`MLP_not_mask`** — feed-forward models with optional masking behavior  
- **`LightGBM`** — gradient-boosted decision trees on engineered features  

Use these to compare **sequence models** (Tasks 2–3) against **static-feature** baselines.

---

## Dependencies

Requirements vary slightly per subproject. In general you will need:

- **Python 3.8+** (recommended)  
- **PyTorch** (for neural models in Tasks 2–4)  
- **NumPy**, common scientific stack  
- **LightGBM / CatBoost** where those trainers are used  

Install packages as needed per script imports (e.g. `pip install torch numpy tqdm`). For reproducibility, consider pinning versions once your environment is stable.

---

## Data format (typical)

- **Trajectory NPZ:** sequences with channels such as longitude, latitude, SOG, COG (often sine/cosine), and normalized time-gap features; labels correspond to ship-type categories.  
- **Splits:** many trainers split by **MMSI** so that the same vessel does not appear in both train and test sets.

Exact feature lists and class counts are documented in the README inside each baseline folder (e.g. Task 2 `TCN`).

---

## How to run

1. Prepare data using **Task 1** scripts (or your own pipeline) so paths match NPZ layout expected by Task 2–4 loaders.  
2. Open the desired subfolder (`task2/TCN`, `task3/MBP-SNet`, etc.).  
3. Follow that folder’s **README** or `train.py --help` for CLI arguments.  
4. Replace hard-coded paths (e.g. `F:\...`) with your dataset location.

---

Root-level notes in some folders (e.g. `模型说明.txt`) are supplementary and may be in Chinese.

---

## Citation

If you use this codebase in academic work, please cite your associated paper or technical report once it is available, and acknowledge the dataset source for AIS data accordingly.

---

## License

Specify your license here before publishing to GitHub (e.g. MIT, Apache-2.0, or “All rights reserved”). This repository is shared as research code; ensure compliance with AIS data provider terms.
