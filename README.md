# Predict Formula 1 — Top-10 Scoring Prediction (2014–2025)

End-to-end data collection, temporal feature engineering, and model benchmarking project evaluating whether strictly **pre-race** features can predict if a Formula 1 driver will finish in the points (**Top 10**, `position_order <= 10`) on unseen future seasons.

---

## 1. Data Source & Pagination Audit

All datasets are collected from the **Jolpica F1 API** (`https://api.jolpi.ca/ergast/f1/`), the open-source successor to the Ergast F1 API, using [`scripts/collect_data.py`](scripts/collect_data.py).

An initial audit of the original CSV files revealed severe pagination truncation caused by the API's `limit=100` cap without `offset` iteration:

| Metric (Hybrid Era: 2014–2025) | Original Truncated CSVs | Fixed Paginated Collection |
| :--- | :---: | :---: |
| Seasons covered | 2014–2025 (12 seasons) | 2014–2025 (12 seasons) |
| Unique races in `results.csv` | **62** (out of 252) | **252** (100% verified) |
| Driver-race results (`results.csv`) | **1,200** (capped at 100/season) | **5,105** (100% verified vs. `MRData.total`) |
| Qualifying entries (`qualifying.csv`) | Truncated in 28/32 seasons | **5,089** (100% verified vs. `MRData.total`) |

Broken single-round standings files (`driver_standings.csv`, `constructor_standings.csv`) were removed; pre-round cumulative championship points are now computed directly from the complete chronological `results.csv` with zero leakage. Every season's row counts and verification metadata are logged in [`dataset/collection_metadata.json`](dataset/collection_metadata.json).

---

## 2. Methodology (Leak-Free Temporal Setup)

### Target
- Binary classification: `scored = 1` if `position_order <= 10`, else `0` (consistent across all 2014–2025 races).

### Strictly Pre-Race Features (14 Features)
Every feature is known **before lights out** and computed chronologically with `.shift(1)` / pre-round offsets:
- **Grid & Qualifying:** `effective_grid` (maps pit-lane starts `grid == 0` to `max_grid + 1` instead of treating 0 as better than P1), `is_pit_lane_start`, `qualifying_position_filled`, `quali_missing`, `grid_penalty_delta` (`effective_grid - qualifying_position`), and `round`.
- **Lagged Driver Form:** `driver_races_exp`, `driver_top10_rate_last5`, `driver_avg_finish_last5`, `driver_dnf_rate_last10` (normalizing the 2023+ Jolpica schema shift from `"+1 Lap"` to `"Lapped"` so lapped finishers are not misclassified as DNFs), and `driver_season_pts_pre`.
- **Lagged Constructor Form (round-level to prevent teammate leakage):** `constructor_top10_rate_last5`, `constructor_avg_finish_last5`, and `constructor_season_pts_pre`.

*Note on concept drift:* Static one-hot encoding of `constructor_id` was tested and excluded because team competitiveness shifts heavily across F1 eras (e.g., Mercedes 2014–2021 vs. McLaren 2024–2025), degrading out-of-time generalization compared to rolling constructor form.

### Temporal Train / Test Split
- **Training set:** 2014–2023 (**204 races**, **4,147** driver-race entries; positive rate `49.19%`).
- **Held-out temporal test set:** 2024–2025 (**48 races**, **958** driver-race entries; positive rate `50.10%`).
- All imputers and scalers are fitted strictly on training data inside `scikit-learn` `Pipeline` objects.

---

## 3. Results (2024–2025 Held-Out Temporal Test Set)

All models and baselines were evaluated on the exact same 958 driver-race entries from the 2024–2025 seasons (`scripts/train_evaluate.py`):

| Model / Baseline | Accuracy | F1-Score | Precision | Recall | ROC-AUC | vs. Majority (pp) | vs. `grid <= 10` (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline: Majority Class | 49.90% | 0.000 | 0.000 | 0.000 | — | 0.00 | -30.90 |
| **Baseline: Rule (`grid <= 10`)** | **80.79%** | **0.808** | 0.808 | 0.808 | — | **+30.90** | **0.00** |
| **Baseline: Rule (`1 <= grid <= 10`)** | **80.79%** | **0.808** | 0.808 | 0.808 | — | **+30.90** | **0.00** |
| Logistic Regression | 79.33% | 0.786 | **0.818** | 0.756 | **0.877** | +29.44 | -1.46 |
| SVM (RBF) | 78.91% | 0.786 | 0.801 | 0.771 | 0.863 | +29.02 | -1.88 |
| Random Forest | 78.60% | 0.787 | 0.786 | 0.788 | 0.875 | +28.71 | -2.19 |
| HistGradientBoosting | 78.60% | 0.786 | 0.787 | 0.785 | 0.870 | +28.71 | -2.19 |
| MLP (Neural Network) | 78.60% | 0.784 | 0.794 | 0.773 | 0.873 | +28.71 | -2.19 |
| Decision Tree (`max_depth=5`) | 78.39% | 0.792 | 0.766 | **0.819** | 0.851 | +28.50 | -2.40 |

![Model Comparison](results/model_comparison.png)

### Key Finding (Honest Assessment)
- **None of the ML models outperformed the simple `grid <= 10` heuristic on binary classification accuracy.** On unseen 2024–2025 races, predicting that top-10 starters score points already reaches **80.79%** accuracy, while the best ML model (**Logistic Regression**) reaches **79.33%** (**-1.46 pp** vs. the grid rule, and **+29.44 pp** vs. the majority-class baseline).
- Comparing ML models solely against the 50% majority baseline creates a misleading impression of predictive lift; benchmarking against the domain heuristic shows that qualifying/starting grid position already concentrates most of the pre-race signal.
- Where ML models still add value over the binary rule is **continuous probability ranking** (**ROC-AUC up to `0.877`** with Logistic Regression and `0.875` with Random Forest), which distinguishes borderline P9–P12 starters from dominant P1–P3 starters.

---

## 4. Limitations

1. **Unobserved race-day variance:** The ~19% of outcomes where starting position flips across the Top-10 boundary are driven primarily by events unavailable before lights out (weather changes, Safety Cars, collisions, mechanical DNFs, pit-stop strategy, and tire degradation).
2. **Cross-season concept drift:** Technical regulation updates, mid-season car upgrades, and driver transfers shift team pace faster than 5-race rolling averages capture.
3. **Missing practice telemetry:** Incorporating free-practice long-run lap times (e.g., via FastF1) and weather forecasts would likely be needed to meaningfully surpass the starting-grid heuristic.
4. **Pit-lane encoding in 2024–2025:** While `is_pit_lane_start` handles `grid == 0` (52 cases in 2014–2023), the Jolpica API recorded zero `grid == 0` rows in 2024–2025, making `grid <= 10` and `1 <= grid <= 10` identical on the test set.

---

## 5. Reproducibility

```bash
pip install -r requirements.txt

# 1. Re-collect complete paginated 2014-2025 datasets from Jolpica F1 API
python scripts/collect_data.py --start-season 2014 --end-season 2025

# 2. Run temporal evaluation (outputs results/metrics.json and results/model_comparison.png)
python scripts/train_evaluate.py
```

The interactive walkthrough with EDA plots and full outputs is also available in [`codigo.ipynb`](codigo.ipynb).
