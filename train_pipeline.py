"""
End-to-end training pipeline for IT3190-Group21:
Early Warning System for Student Dropout Risk & Academic Outcomes.

Steps:
1. Load raw UCI dataset (Predict Students' Dropout and Academic Success).
2. Feature selection (14 core raw features) & Feature Engineering (3 derived features -> 17 total).
3. Stratified 80/20 Train/Test split (random_state=42) BEFORE scaling to prevent data leakage.
4. Fit ColumnTransformer (RobustScaler for continuous/count + passthrough for binary).
5. Tune 3 diverse Tier-1 Base Models (RandomForest, XGBoost with balanced sample_weight, SVC)
   using 5-fold StratifiedKFold optimizing f1_macro.
6. Build OOF meta-features (N x 9 -> drop *_prob_2 -> N x 6 to eliminate collinearity).
7. Tune Tier-2 Meta-Model (LogisticRegression L2, lbfgs, balanced) on N x 6 meta-features.
8. Evaluate on Test set (F1-Macro, Recall Dropout, Accuracy, Confusion Matrix, meta_model.coef_).
9. Save preprocessor.pkl, model_stacking.pkl, processed CSVs, and models/metrics_summary.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ROOT_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "data.csv"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

TARGET_COL = "Target"
TARGET_MAP = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}
CLASS_NAMES = ["Dropout", "Enrolled", "Graduate"]

RAW_CORE_FEATURES = [
    # Hồ sơ & Tài chính (6)
    "Age at enrollment",
    "Gender",
    "Scholarship holder",
    "Tuition fees up to date",
    "Debtor",
    "Admission grade",
    # Học kỳ 1 (4)
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (evaluations)",
    # Học kỳ 2 (4)
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (evaluations)",
]

ENGINEERED_FEATURES = [
    "pass_rate_sem1",
    "pass_rate_sem2",
    "grade_trend",
]

FEATURE_NAMES = RAW_CORE_FEATURES + ENGINEERED_FEATURES

BINARY_COLS = [
    "Gender",
    "Scholarship holder",
    "Tuition fees up to date",
    "Debtor",
]

CONTINUOUS_COLS = [col for col in FEATURE_NAMES if col not in BINARY_COLS]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the 3 domain-engineered features from raw curricular columns."""
    out = df.copy()
    out["pass_rate_sem1"] = out["Curricular units 1st sem (approved)"] / np.maximum(
        out["Curricular units 1st sem (enrolled)"], 1
    )
    out["pass_rate_sem2"] = out["Curricular units 2nd sem (approved)"] / np.maximum(
        out["Curricular units 2nd sem (enrolled)"], 1
    )
    out["grade_trend"] = (
        out["Curricular units 2nd sem (grade)"] - out["Curricular units 1st sem (grade)"]
    )
    return out


def prepare_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw UCI dataset, engineer features, and perform stratified 80/20 split."""
    df_raw = pd.read_csv(RAW_DATA_PATH, sep=";")
    df_raw.columns = df_raw.columns.str.strip()

    df_feat = engineer_features(df_raw)
    df_clean = df_feat[FEATURE_NAMES + [TARGET_COL]].copy()
    df_clean[TARGET_COL] = df_clean[TARGET_COL].map(TARGET_MAP).astype(int)

    train_df, test_df = train_test_split(
        df_clean,
        test_size=0.20,
        random_state=42,
        stratify=df_clean[TARGET_COL],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(PROCESSED_DIR / "train_data_cleaned.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test_data_cleaned.csv", index=False)

    return train_df, test_df


def build_preprocessor() -> ColumnTransformer:
    """ColumnTransformer: RobustScaler on continuous/count features, passthrough on binary."""
    return ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), CONTINUOUS_COLS),
            ("bin", "passthrough", BINARY_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_oof_proba_with_weights(
    estimator, X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold, sample_weight: np.ndarray | None
) -> np.ndarray:
    """Compute leak-free out-of-fold probabilities, supporting per-fold sample_weight."""
    if sample_weight is None:
        return cross_val_predict(estimator, X, y, cv=cv, method="predict_proba", n_jobs=-1)

    n_classes = len(np.unique(y))
    oof = np.zeros((len(X), n_classes), dtype=float)
    y_arr = np.asarray(y)
    for train_idx, val_idx in cv.split(X, y_arr):
        est = clone(estimator)
        est.fit(
            X.iloc[train_idx],
            y_arr[train_idx],
            sample_weight=sample_weight[train_idx],
        )
        oof[val_idx] = est.predict_proba(X.iloc[val_idx])
    return oof


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute the core evaluation metrics for dropout early warning."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "recall_dropout": float(recall_score(y_true, y_pred, labels=[0], average=None)[0]),
        "recall_enrolled": float(recall_score(y_true, y_pred, labels=[1], average=None)[0]),
        "recall_graduate": float(recall_score(y_true, y_pred, labels=[2], average=None)[0]),
        "f1_per_class": {
            CLASS_NAMES[i]: float(val)
            for i, val in enumerate(f1_score(y_true, y_pred, labels=[0, 1, 2], average=None))
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }


def main() -> None:
    t0 = time.time()
    print("=== 1. PREPARING DATASET (UCI Student Dropout) ===")
    train_df, test_df = prepare_dataset()
    print(f"Train shape: {train_df.shape} | Test shape: {test_df.shape}")
    print("Train class distribution:\n", train_df[TARGET_COL].value_counts(normalize=True).sort_index().round(4))

    X_train = train_df[FEATURE_NAMES]
    y_train = train_df[TARGET_COL]
    X_test = test_df[FEATURE_NAMES]
    y_test = test_df[TARGET_COL]

    print("\n=== 2. PREPROCESSING (ColumnTransformer: RobustScaler + passthrough) ===")
    preprocessor = build_preprocessor()
    X_train_scaled_arr = preprocessor.fit_transform(X_train)
    X_test_scaled_arr = preprocessor.transform(X_test)
    scaled_feature_names = list(preprocessor.get_feature_names_out())

    X_train_scaled = pd.DataFrame(X_train_scaled_arr, columns=scaled_feature_names)
    X_test_scaled = pd.DataFrame(X_test_scaled_arr, columns=scaled_feature_names)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    sample_weights_train = compute_sample_weight(class_weight="balanced", y=y_train)

    print("\n=== 3. TIER 1: TUNING BASE MODELS (5-Fold StratifiedKFold, f1_macro) ===")
    base_specs = {
        "RandomForest": (
            RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1),
            {
                "n_estimators": [200, 400],
                "max_depth": [10, 15, None],
                "min_samples_split": [2, 5, 10],
            },
            False,
        ),
        "XGBoost": (
            XGBClassifier(
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss",
                random_state=42,
                n_jobs=-1,
            ),
            {
                "n_estimators": [150, 300],
                "max_depth": [3, 5],
                "learning_rate": [0.05, 0.1],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.8, 1.0],
            },
            True,
        ),
        "SVC": (
            SVC(probability=True, class_weight="balanced", random_state=42),
            {
                "kernel": ["rbf", "linear"],
                "C": [0.5, 1.0, 5.0],
                "gamma": ["scale", "auto"],
            },
            False,
        ),
    }

    best_base_models: list[tuple[str, object]] = []
    best_params: dict[str, dict] = {}
    base_metrics: dict[str, dict] = {}
    meta_train_cols: dict[str, np.ndarray] = {}
    meta_test_cols: dict[str, np.ndarray] = {}

    for name, (estimator, param_grid, use_sample_weight) in base_specs.items():
        t_m = time.time()
        print(f"\n>>> GridSearchCV for {name}...")
        gs = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            scoring="f1_macro",
            cv=skf,
            n_jobs=-1,
            refit=True,
        )
        if use_sample_weight:
            gs.fit(X_train_scaled, y_train, sample_weight=sample_weights_train)
        else:
            gs.fit(X_train_scaled, y_train)

        best_est = gs.best_estimator_
        best_params[name] = gs.best_params_
        print(f"    Best CV F1-Macro: {gs.best_score_:.4f} | Params: {gs.best_params_} ({time.time() - t_m:.1f}s)")

        # Generate OOF probabilities on Train (N x 3)
        oof_probs = get_oof_proba_with_weights(
            clone(best_est),
            X_train_scaled,
            y_train,
            skf,
            sample_weights_train if use_sample_weight else None,
        )
        oof_preds = np.argmax(oof_probs, axis=1)

        # Predict Test probabilities using refitted best estimator
        test_probs = best_est.predict_proba(X_test_scaled)
        test_preds = np.argmax(test_probs, axis=1)

        base_metrics[name] = {
            "cv_f1_macro": float(gs.best_score_),
            "oof": evaluate_predictions(y_train.values, oof_preds),
            "test": evaluate_predictions(y_test.values, test_preds),
        }
        print(
            f"    Test -> F1-Macro: {base_metrics[name]['test']['f1_macro']:.4f} | "
            f"Recall(Dropout): {base_metrics[name]['test']['recall_dropout']:.4f} | "
            f"Accuracy: {base_metrics[name]['test']['accuracy']:.4f}"
        )

        # Keep only prob_0 and prob_1 (drop prob_2 to eliminate collinearity: P0+P1+P2=1)
        meta_train_cols[f"{name}_prob_0"] = oof_probs[:, 0]
        meta_train_cols[f"{name}_prob_1"] = oof_probs[:, 1]
        meta_test_cols[f"{name}_prob_0"] = test_probs[:, 0]
        meta_test_cols[f"{name}_prob_1"] = test_probs[:, 1]

        best_base_models.append((name, best_est))

    X_meta_train = pd.DataFrame(meta_train_cols)
    X_meta_test = pd.DataFrame(meta_test_cols)
    meta_feature_names = list(X_meta_train.columns)
    print(f"\nMeta-features shape -> Train: {X_meta_train.shape} | Test: {X_meta_test.shape}")
    print("Meta-feature columns (N x 6):", meta_feature_names)

    print("\n=== 4. TIER 2: TUNING META-MODEL (LogisticRegression L2, lbfgs, balanced) ===")
    # Tối ưu neg_log_loss để vừa giữ F1-Macro cao vừa đảm bảo xác suất P(Dropout) hiệu chỉnh tốt cho Gauge (0-100%)
    meta_base = LogisticRegression(
        solver="lbfgs",
        class_weight="balanced",
        max_iter=2000,
        random_state=42,
    )
    meta_gs = GridSearchCV(
        estimator=meta_base,
        param_grid={"C": [0.001, 0.01, 0.1, 1.0, 10.0]},
        scoring="neg_log_loss",
        cv=skf,
        n_jobs=-1,
        refit=True,
    )
    meta_gs.fit(X_meta_train, y_train)
    meta_model = meta_gs.best_estimator_
    best_params["Meta_LogisticRegression"] = meta_gs.best_params_

    stack_oof_probs = cross_val_predict(
        clone(meta_model), X_meta_train, y_train, cv=skf, method="predict_proba", n_jobs=-1
    )
    stack_oof_preds = np.argmax(stack_oof_probs, axis=1)

    stack_test_probs = meta_model.predict_proba(X_meta_test)
    stack_test_preds = meta_model.predict(X_meta_test)

    stack_metrics = {
        "cv_f1_macro": float(meta_gs.best_score_),
        "oof": evaluate_predictions(y_train.values, stack_oof_preds),
        "test": evaluate_predictions(y_test.values, stack_test_preds),
    }

    print(f"Best Meta C: {meta_gs.best_params_} | CV Neg-LogLoss: {meta_gs.best_score_:.4f}")
    print(
        f"Stacking Test -> F1-Macro: {stack_metrics['test']['f1_macro']:.4f} | "
        f"Recall(Dropout): {stack_metrics['test']['recall_dropout']:.4f} | "
        f"Accuracy: {stack_metrics['test']['accuracy']:.4f}"
    )
    print("\nClassification Report (Stacking on Test Set):")
    print(classification_report(y_test, stack_test_preds, target_names=CLASS_NAMES, digits=4))

    meta_coef_dict = {
        CLASS_NAMES[i]: {
            col: float(meta_model.coef_[i, j]) for j, col in enumerate(meta_feature_names)
        }
        for i in range(len(CLASS_NAMES))
    }

    print("\n=== 5. SAVING ARTIFACTS ===")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, ROOT_DIR / "preprocessor.pkl")

    model_bundle = {
        "base_models": best_base_models,
        "meta_model": meta_model,
        "feature_names": FEATURE_NAMES,
        "scaled_feature_names": scaled_feature_names,
        "meta_feature_names": meta_feature_names,
        "binary_cols": BINARY_COLS,
        "continuous_cols": CONTINUOUS_COLS,
        "class_names": CLASS_NAMES,
        "best_params": best_params,
        "metrics": {
            "base_models": base_metrics,
            "stacking": stack_metrics,
        },
        "meta_coef": meta_coef_dict,
    }
    joblib.dump(model_bundle, ROOT_DIR / "model_stacking.pkl")

    metrics_summary = {
        "dataset": {
            "total_samples": int(len(train_df) + len(test_df)),
            "train_samples": int(len(train_df)),
            "test_samples": int(len(test_df)),
            "n_features": len(FEATURE_NAMES),
            "feature_names": FEATURE_NAMES,
            "class_names": CLASS_NAMES,
        },
        "best_params": best_params,
        "base_models": base_metrics,
        "stacking": stack_metrics,
        "meta_coef": meta_coef_dict,
    }
    (MODELS_DIR / "metrics_summary.json").write_text(
        json.dumps(metrics_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Saved: preprocessor.pkl, model_stacking.pkl, models/metrics_summary.json")
    print(f"Total runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
