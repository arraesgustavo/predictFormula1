#!/usr/bin/env python3
"""Temporal training and evaluation pipeline for Formula 1 Top-10 scoring prediction.

Methodological guarantees:
1. Uses complete, properly paginated 2014-2025 hybrid-era datasets (252 races, 5,105 results).
2. Uses strictly pre-race features (grid, qualifying, lagged driver/constructor form,
   and pre-round season points) with zero post-race data leakage.
3. Splits train/test chronologically (train: 2014-2023, test: 2024-2025).
4. Evaluates every ML model against the majority-class baseline and starting-grid
   heuristics (`grid <= 10` and `1 <= grid <= 10`) on the exact same held-out test set.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "dataset"
RESULTS_DIR = REPO_ROOT / "results"
TEST_START_SEASON = 2024

FEATURE_COLUMNS = [
    "effective_grid",
    "is_pit_lane_start",
    "qualifying_position_filled",
    "quali_missing",
    "grid_penalty_delta",
    "round",
    "driver_races_exp",
    "driver_top10_rate_last5",
    "driver_avg_finish_last5",
    "driver_dnf_rate_last10",
    "constructor_top10_rate_last5",
    "constructor_avg_finish_last5",
    "driver_season_pts_pre",
    "constructor_season_pts_pre",
]


def load_and_build_features(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    results = pd.read_csv(data_dir / "results.csv")
    races = pd.read_csv(data_dir / "races.csv")
    qualifying = pd.read_csv(data_dir / "qualifying.csv")

    assert not results.duplicated(subset=["race_id", "driver_id"]).any(), (
        "Duplicate (race_id, driver_id) detected in results.csv"
    )

    df = results.merge(
        races[["race_id", "date", "circuit_id", "race_name"]],
        on="race_id",
        how="left",
        validate="many_to_one",
    )
    df = df.merge(
        qualifying[["race_id", "driver_id", "qualifying_position"]],
        on=["race_id", "driver_id"],
        how="left",
        validate="one_to_one",
    )

    # Sort chronologically before any lagged/cumulative feature engineering
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)

    # Target: Top-10 finish scores championship points (2014-2025 F1 rules)
    df["scored"] = (df["position_order"] <= 10).astype(int)

    # Normalize classified finish vs. DNF across Jolpica schema shift ("+1 Lap" -> "Lapped" in 2023+)
    status_str = df["status"].fillna("").astype(str)
    finished_mask = status_str.isin(["Finished", "Lapped"]) | status_str.str.startswith("+")
    df["_is_dnf"] = (~finished_mask).astype(int)

    # Pre-race grid & qualifying features
    # grid == 0 denotes a pit-lane start (back of field, NOT ahead of P1)
    max_grid_per_race = df.groupby("race_id")["grid"].transform("max")
    df["is_pit_lane_start"] = (df["grid"] == 0).astype(int)
    df["effective_grid"] = np.where(df["grid"] == 0, max_grid_per_race + 1, df["grid"])
    df["quali_missing"] = df["qualifying_position"].isna().astype(int)
    df["qualifying_position_filled"] = df["qualifying_position"].fillna(df["effective_grid"])
    df["grid_penalty_delta"] = df["effective_grid"] - df["qualifying_position_filled"]

    # Strictly lagged driver historical form (shifted by 1 race to prevent leakage)
    drv_grp = df.groupby("driver_id", sort=False)
    df["driver_races_exp"] = drv_grp.cumcount()
    df["driver_top10_rate_last5"] = drv_grp["scored"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    df["driver_avg_finish_last5"] = drv_grp["position_order"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    df["driver_dnf_rate_last10"] = drv_grp["_is_dnf"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    )

    # Strictly lagged constructor form computed at round level (prevents same-race teammate leakage)
    con_round = (
        df.groupby(["season", "round", "constructor_id"], as_index=False)
        .agg(
            con_round_scored_rate=("scored", "mean"),
            con_round_avg_finish=("position_order", "mean"),
            con_round_points=("points", "sum"),
        )
        .sort_values(["season", "round", "constructor_id"])
    )
    con_grp = con_round.groupby("constructor_id", sort=False)
    con_round["constructor_top10_rate_last5"] = con_grp["con_round_scored_rate"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    con_round["constructor_avg_finish_last5"] = con_grp["con_round_avg_finish"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    con_round["constructor_season_pts_pre"] = (
        con_round.groupby(["season", "constructor_id"])["con_round_points"].cumsum()
        - con_round["con_round_points"]
    )
    df = df.merge(
        con_round[
            [
                "season",
                "round",
                "constructor_id",
                "constructor_top10_rate_last5",
                "constructor_avg_finish_last5",
                "constructor_season_pts_pre",
            ]
        ],
        on=["season", "round", "constructor_id"],
        how="left",
        validate="many_to_one",
    )

    # Pre-round cumulative driver season points (current race subtracted -> zero leakage)
    df["driver_season_pts_pre"] = (
        df.groupby(["season", "driver_id"])["points"].cumsum() - df["points"]
    )

    return df


def evaluate_predictions(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict:
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)) if y_score is not None else None,
    }


def run_evaluation(test_start_season: int = TEST_START_SEASON) -> dict:
    df = load_and_build_features()

    train_df = df[df["season"] < test_start_season].copy()
    test_df = df[df["season"] >= test_start_season].copy()

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df["scored"].to_numpy()
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df["scored"].to_numpy()

    # 1. Baselines on the exact same held-out temporal test set
    majority_class = int(round(y_train.mean()))
    y_pred_majority = np.full_like(y_test, majority_class)
    y_pred_grid_le10 = (test_df["grid"].to_numpy() <= 10).astype(int)
    y_pred_grid_1to10 = (
        (test_df["grid"].to_numpy() >= 1) & (test_df["grid"].to_numpy() <= 10)
    ).astype(int)

    rows = [
        evaluate_predictions("Baseline: Majority Class", y_test, y_pred_majority),
        evaluate_predictions("Baseline: Rule (grid <= 10)", y_test, y_pred_grid_le10),
        evaluate_predictions("Baseline: Rule (1 <= grid <= 10)", y_test, y_pred_grid_1to10),
    ]

    # 2. ML models trained strictly on 2014-2023 pre-race features
    models = {
        "Logistic Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "Decision Tree (depth=5)": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300, max_depth=6, min_samples_leaf=15, random_state=42, n_jobs=-1
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=150, max_depth=3, learning_rate=0.05, min_samples_leaf=30, random_state=42
                    ),
                ),
            ]
        ),
        "SVM (RBF)": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", random_state=42)),
            ]
        ),
        "MLP (Neural Network)": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(16,),
                        alpha=0.5,
                        max_iter=500,
                        early_stopping=True,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        if hasattr(pipe, "predict_proba"):
            y_score = pipe.predict_proba(X_test)[:, 1]
        elif hasattr(pipe, "decision_function"):
            y_score = pipe.decision_function(X_test)
        else:
            y_score = None
        rows.append(evaluate_predictions(name, y_test, y_pred, y_score))

    maj_acc = rows[0]["accuracy"]
    grid_le10_acc = rows[1]["accuracy"]
    grid_1to10_acc = rows[2]["accuracy"]
    for r in rows:
        r["delta_vs_majority_pp"] = round((r["accuracy"] - maj_acc) * 100.0, 2)
        r["delta_vs_grid_le10_pp"] = round((r["accuracy"] - grid_le10_acc) * 100.0, 2)
        r["delta_vs_grid_1to10_pp"] = round((r["accuracy"] - grid_1to10_acc) * 100.0, 2)

    summary = {
        "dataset": {
            "seasons_all": f"{int(df['season'].min())}-{int(df['season'].max())}",
            "total_results": int(len(df)),
            "total_races": int(df["race_id"].nunique()),
            "train_seasons": f"{int(train_df['season'].min())}-{int(train_df['season'].max())}",
            "train_results": int(len(train_df)),
            "train_races": int(train_df["race_id"].nunique()),
            "test_seasons": f"{int(test_df['season'].min())}-{int(test_df['season'].max())}",
            "test_results": int(len(test_df)),
            "test_races": int(test_df["race_id"].nunique()),
            "train_positive_rate": round(float(y_train.mean()), 4),
            "test_positive_rate": round(float(y_test.mean()), 4),
            "pit_lane_starts_train": int(train_df["is_pit_lane_start"].sum()),
            "pit_lane_starts_test": int(test_df["is_pit_lane_start"].sum()),
        },
        "results": rows,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Save visual comparison chart
    res_df = pd.DataFrame(rows)
    plt.figure(figsize=(10, 5.2))
    palette = [
        "#8d99ae" if m.startswith("Baseline:") else "#2b59c3" for m in res_df["model"]
    ]
    ax = sns.barplot(data=res_df, y="model", x="accuracy", palette=palette, hue="model", legend=False)
    plt.axvline(
        grid_1to10_acc,
        color="#d90429",
        linestyle="--",
        linewidth=1.3,
        label=f"Rule 1 <= grid <= 10 ({grid_1to10_acc:.2%})",
    )
    plt.xlim(0.45, 0.90)
    plt.xlabel("Temporal Test Accuracy (2024-2025 Seasons, n=958 driver-race entries)")
    plt.ylabel("")
    plt.title("F1 Top-10 Scoring Prediction: ML Models vs. Baselines (Temporal Split)")
    for i, acc in enumerate(res_df["accuracy"]):
        ax.text(acc + 0.004, i, f"{acc:.2%}", va="center", fontsize=9)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_comparison.png", dpi=150)
    plt.close()

    return summary


if __name__ == "__main__":
    out = run_evaluation()
    print("=== DATASET SUMMARY ===")
    print(json.dumps(out["dataset"], indent=2))
    print("\n=== TEMPORAL TEST EVALUATION (2024-2025) ===")
    df_out = pd.DataFrame(out["results"])
    print(df_out.to_string(index=False))
