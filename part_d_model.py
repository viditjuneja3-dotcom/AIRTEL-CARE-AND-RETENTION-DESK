import os
import json
import time

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    cross_val_predict
)

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from imblearn.over_sampling import SMOTE

# =====================================================
# SETTINGS
# =====================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
ALPHA = 0.05

OUTPUT_DIR = "outputs"
INPUT_FILE = "outputs/subscriber_features.csv"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =====================================================
# CANDIDATE FEATURES
# =====================================================

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb"
]

CATEGORICAL_FEATURES = [
    "line",
    "contract"
]

CANDIDATES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LEAK_FEATURES = [
    "retention_offer_declined",
    "cancellation_reason"
]

# =====================================================
# HELPER FUNCTIONS
# =====================================================

def save_json(filename, data):
    with open(
        os.path.join(OUTPUT_DIR, filename),
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            data,
            file,
            indent=4
        )

def make_pipeline_for(model):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        model
    )

def create_logistic(class_weight=None):
    return LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
        class_weight=class_weight
    )

# =====================================================
# LOAD DATA AND PREPARE FEATURES
# =====================================================

def load_data():
    df = pd.read_csv(
        INPUT_FILE,
        keep_default_na=False
    )
    required = (
        ["subscriber_id", "churned"]
        + CANDIDATES
        + LEAK_FEATURES
    )
    missing = [
        col for col in required
        if col not in df.columns
    ]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )
    for col in [
        "tickets_90d",
        "high_priority_tickets"
    ]:
        df[col] = pd.to_numeric(
            df[col].replace("", np.nan),
            errors="coerce"
        ).fillna(0)
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(
            df[col].replace("", np.nan),
            errors="coerce"
        )
    y = pd.to_numeric(
        df["churned"],
        errors="raise"
    ).astype(int)
    X = pd.get_dummies(
        df[CANDIDATES],
        columns=["line", "contract"],
        drop_first=True
    ).astype(float)
    if X.shape[1] != 12:
        raise ValueError(
            f"Expected 12 encoded columns, got {X.shape[1]}: "
            f"{list(X.columns)}"
        )
    return df, X, y

# =====================================================
# TRAIN TEST SPLIT AND BASELINE
# =====================================================

def create_split(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
    lazy_predictions = np.zeros(
        len(y_test),
        dtype=int
    )
    baseline = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": float(
            accuracy_score(y_test, lazy_predictions)
        ),
        "lazy_recall": float(
            recall_score(
                y_test,
                lazy_predictions,
                zero_division=0
            )
        )
    }
    return X_train, X_test, y_train, y_test, baseline

# =====================================================
# LEAKAGE SCAN
# =====================================================

def create_leakage_scan(df, y):
    scan_data = df[NUMERIC_FEATURES].copy()
    scan_data["avg_resolution_hours"] = (
        scan_data["avg_resolution_hours"]
        .fillna(
            scan_data["avg_resolution_hours"].median()
        )
    )
    scan_data["cancellation_reason"] = (
        df["cancellation_reason"]
        .astype(str)
        .str.strip()
        .ne("")
        .astype(int)
    )
    scan_data["retention_offer_declined"] = (
        pd.to_numeric(
            df["retention_offer_declined"],
            errors="coerce"
        )
    )
    results = []
    for feature in NUMERIC_FEATURES + LEAK_FEATURES:
        values = pd.to_numeric(
            scan_data[feature],
            errors="coerce"
        )
        values = values.fillna(
            values.median()
        )
        auc = roc_auc_score(
            y,
            values
        )
        auc = max(
            auc,
            1 - auc
        )
        results.append({
            "feature": feature,
            "single_feature_auc": auc,
            "flagged": bool(auc >= 0.90)
        })
    result = pd.DataFrame(results)
    result.to_csv(
        f"{OUTPUT_DIR}/leakage_scan.csv",
        index=False
    )
    return result

# =====================================================
# LEAKAGE MODEL COMPARISON
# =====================================================

def leakage_model_comparison(
    df,
    X,
    X_train,
    X_test,
    y_train,
    y_test
):
    results = []
    leak_df = pd.DataFrame(index=df.index)
    leak_df["retention_offer_declined"] = (
        pd.to_numeric(
            df["retention_offer_declined"],
            errors="coerce" 
        )
    )
    leak_df["cancellation_reason"] = (
        df["cancellation_reason"]
        .astype(str)
        .str.strip()
        .ne("")
        .astype(int)
    )
    X_with_leaks = pd.concat(
        [X, leak_df],
        axis=1
    )
    X_leak_train = X_with_leaks.loc[
        X_train.index
    ]
    X_leak_test = X_with_leaks.loc[
        X_test.index
    ]
    variants = {
        "clean": (X_train, X_test),
        "with_leaks": (X_leak_train, X_leak_test)
    }
    for name, (train_x, test_x) in variants.items():
        model = make_pipeline_for(
            create_logistic()
        )
        model.fit(
            train_x,
            y_train
        )
        probabilities = model.predict_proba(
            test_x
        )[:, 1]
        auc = roc_auc_score(
            y_test,
            probabilities
        )
        coefficients = (
            model.named_steps["logisticregression"]
            .coef_[0]
        )
        absolute_coefficients = np.abs(
            coefficients
        )
        largest = absolute_coefficients.max()
        other = np.delete(
            absolute_coefficients,
            absolute_coefficients.argmax()
        )
        results.append({
            "variant": name,
            "test_auc": auc,
            "largest_abs_coefficient": largest,
            "median_abs_other_coefficients": np.median(other)
        })
    pd.DataFrame(results).to_csv(
        f"{OUTPUT_DIR}/leakage_model_comparison.csv",
        index=False
    )

# =====================================================
# DEFINE 16 MODELS
# =====================================================

def get_models():
    models = {}
    models["lr"] = create_logistic()
    for k in [3, 5, 7, 9, 11]:
        models[f"knn_k{k}"] = KNeighborsClassifier(
            n_neighbors=k,
            p=2
        )
    models["knn_k7_manhattan"] = KNeighborsClassifier(
        n_neighbors=7,
        p=1
    )
    models["dt_entropy"] = DecisionTreeClassifier(
        criterion="entropy",
        random_state=RANDOM_STATE
    )
    models["dt_gini"] = DecisionTreeClassifier(
        criterion="gini",
        random_state=RANDOM_STATE
    )
    models["dt_entropy_d4"] = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=4,
        random_state=RANDOM_STATE
    )
    for n in [10, 20, 50, 100]:
        models[f"rf_{n}"] = RandomForestClassifier(
            n_estimators=n,
            random_state=RANDOM_STATE
        )
    models["gb_lr0.1"] = GradientBoostingClassifier(
        learning_rate=0.1,
        max_depth=3,
        n_estimators=100,
        random_state=RANDOM_STATE
    )
    models["gb_lr0.5"] = GradientBoostingClassifier(
        learning_rate=0.5,
        max_depth=3,
        n_estimators=100,
        random_state=RANDOM_STATE
    )
    return models

# =====================================================
# CROSS VALIDATION MODEL COMPARISON
# =====================================================

def compare_models(X_train, y_train):
    models = get_models()
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )
    scoring = {
        "f1": "f1",
        "roc_auc": "roc_auc",
        "accuracy": "accuracy"
    }
    results = []
    for name, estimator in models.items():
        print(f"Evaluating model: {name}")
        pipeline = make_pipeline_for(
            estimator
        )
        start = time.perf_counter()
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1
        )
        elapsed = (
            time.perf_counter() - start
        )
        f1_mean = scores["test_f1"].mean()
        f1_std = scores["test_f1"].std(ddof=1)
        auc_mean = scores["test_roc_auc"].mean()
        auc_std = scores["test_roc_auc"].std(ddof=1)
        accuracy_mean = scores["test_accuracy"].mean()
        train_accuracy_mean = (
            scores["train_accuracy"].mean()
        )
        results.append({
            "model": name,
            "cv_f1_mean": f1_mean,
            "cv_f1_std": f1_std,
            "cv_auc_mean": auc_mean,
            "cv_auc_std": auc_std,
            "cv_auc_low": auc_mean - 2 * auc_std,
            "cv_auc_high": auc_mean + 2 * auc_std,
            "cv_accuracy_mean": accuracy_mean,
            "train_accuracy_mean": train_accuracy_mean,
            "fit_seconds_mean": scores["fit_time"].mean()
        })
    result_df = pd.DataFrame(results)
    result_df.to_csv(
        f"{OUTPUT_DIR}/model_comparison.csv",
        index=False
    )
    return result_df

# =====================================================
# HANDLE CLASS IMBALANCE
# =====================================================

def compare_imbalance(
    X_train,
    X_test,
    y_train,
    y_test,
    baseline
):
    results = []
    plain = make_pipeline_for(
        create_logistic()
    )
    plain.fit(
        X_train,
        y_train
    )
    plain_prob = plain.predict_proba(
        X_test
    )[:, 1]
    plain_pred = (
        plain_prob >= 0.5
    ).astype(int)
    balanced = make_pipeline_for(
        create_logistic(
            class_weight="balanced"
        )
    )
    balanced.fit(
        X_train,
        y_train
    )
    balanced_prob = balanced.predict_proba(
        X_test
    )[:, 1]
    balanced_pred = (
        balanced_prob >= 0.5
    ).astype(int)
    imputer = SimpleImputer(
        strategy="median"
    )
    scaler = StandardScaler()
    X_train_imputed = imputer.fit_transform(
        X_train
    )
    X_test_imputed = imputer.transform(
        X_test
    )
    X_train_scaled = scaler.fit_transform(
        X_train_imputed
    )
    X_test_scaled = scaler.transform(
        X_test_imputed
    )
    smote = SMOTE(
        random_state=RANDOM_STATE
    )
    X_smote, y_smote = smote.fit_resample(
        X_train_scaled,
        y_train
    )
    baseline["smote_train_rows"] = int(
        len(y_smote)
    )
    baseline["smote_train_churners"] = int(
        np.sum(y_smote)
    )
    smote_model = create_logistic()
    smote_model.fit(
        X_smote,
        y_smote
    )
    smote_prob = smote_model.predict_proba(
        X_test_scaled
    )[:, 1]
    smote_pred = (
        smote_prob >= 0.5
    ).astype(int)
    strategies = [
        ("none", plain_pred, plain_prob),
        (
            "class_weight_balanced",
            balanced_pred,
            balanced_prob
        ),
        ("smote", smote_pred, smote_prob)
    ]
    for name, predictions, probabilities in strategies:
        results.append({
            "strategy": name,
            "accuracy": accuracy_score(
                y_test,
                predictions
            ),
            "precision": precision_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "recall": recall_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "f1": f1_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "roc_auc": roc_auc_score(
                y_test,
                probabilities
            )
        })
    pd.DataFrame(results).to_csv(
        f"{OUTPUT_DIR}/imbalance_comparison.csv",
        index=False
    )
    return plain, plain_prob

# =====================================================
# CHOOSE OUTREACH THRESHOLD
# =====================================================

def choose_threshold(y_test, probabilities):
    results = []
    thresholds = np.arange(
        0.10,
        0.701,
        0.05
    )
    for threshold in thresholds:
        predictions = (
            probabilities >= threshold
        ).astype(int)
        tp = int(
            ((predictions == 1) & (y_test == 1)).sum()
        )
        fp = int(
            ((predictions == 1) & (y_test == 0)).sum()
        )
        fn = int(
            ((predictions == 0) & (y_test == 1)).sum()
        )
        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )
        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )
        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0
        )
        net_value = (
            tp * 0.35 * 4800
            - (tp + fp) * 500
        )
        results.append({
            "threshold": round(float(threshold), 2),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "net_value_inr": net_value
        })
    result_df = pd.DataFrame(results)
    result_df.to_csv(
        f"{OUTPUT_DIR}/threshold_table.csv",
        index=False
    )
    net_best = result_df.sort_values(
        ["net_value_inr", "threshold"],
        ascending=[False, True]
    ).iloc[0]
    f1_best = result_df.sort_values(
        ["f1", "threshold"],
        ascending=[False, True]
    ).iloc[0]
    chosen = {
        "threshold": float(net_best["threshold"]),
        "net_value_inr": float(net_best["net_value_inr"]),
        "f1_optimal_threshold": float(
            f1_best["threshold"]
        ),
        "net_value_at_f1_optimal_inr": float(
            f1_best["net_value_inr"]
        )
    }
    save_json(
        "chosen_threshold.json",
        chosen
    )
    return chosen

# =====================================================
# LOGISTIC REGRESSION COEFFICIENTS
# =====================================================

def save_coefficients(model, X):
    logistic = model.named_steps[
        "logisticregression"
    ]
    coefficients = pd.DataFrame({
        "feature": X.columns,
        "coefficient": logistic.coef_[0]
    })
    coefficients.to_csv(
        f"{OUTPUT_DIR}/lr_coefficients.csv",
        index=False
    )

# =====================================================
# OUT-OF-FOLD CHURN SCORES
# =====================================================

def create_churn_scores(
    X,
    y,
    df,
    threshold
):
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )
    model = make_pipeline_for(
        create_logistic()
    )
    probabilities = cross_val_predict(
        model,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]
    probabilities_rounded = np.round(
        probabilities,
        4
    )
    risk_band = np.where(
        probabilities >= threshold,
        "High",
        np.where(
            probabilities >= threshold / 2,
            "Medium",
            "Low"
        )
    )
    scores = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": probabilities_rounded,
        "risk_band": risk_band
    })
    scores.to_csv(
        f"{OUTPUT_DIR}/churn_scores.csv",
        index=False
    )
    band_summary = {}
    for band in ["High", "Medium", "Low"]:
        mask = (
            scores["risk_band"] == band
        )
        band_summary[band] = {
            "rows": int(mask.sum()),
            "churn_rate": (
                float(y[mask].mean())
                if mask.sum() > 0
                else None
            )
        }
    summary = {
        "oof_roc_auc": float(
            roc_auc_score(
                y,
                probabilities
            )
        ),
        "threshold": float(threshold),
        "rows_per_band": {
            band: details["rows"]
            for band, details in band_summary.items()
        },
        "churn_rate_per_band": {
            band: details["churn_rate"]
            for band, details in band_summary.items()
        }
    }
    save_json(
        "churn_scores_summary.json",
        summary
    )

# =====================================================
# MAIN FUNCTION
# =====================================================

def main():
    print("=" * 55)
    print("PART D - CHURN MODEL")
    print("=" * 55)

    print("\n1. Loading subscriber features...")
    df, X, y = load_data()

    print("Total subscribers:", len(df))
    print("Total churners:", int(y.sum()))
    print("Encoded features:", X.shape[1])

    print("\n2. Creating train/test split...")
    (
        X_train,
        X_test,
        y_train,
        y_test,
        baseline
    ) = create_split(X, y)

    print("\n3. Saving split and baseline...")
    print(baseline)

    print("\n4. Scanning for data leakage...")
    leakage = create_leakage_scan(
        df,
        y
    )
    print(leakage.to_string(index=False))

    print("\n5. Comparing clean and leaked models...")
    leakage_model_comparison(
        df,
        X,
        X_train,
        X_test,
        y_train,
        y_test
    )

    print("\n6. Comparing 16 model families...")
    model_results = compare_models(
        X_train,
        y_train
    )
    print(
        model_results[
            ["model", "cv_f1_mean", "cv_auc_mean"]
        ].to_string(index=False)
    )

    print("\n7. Comparing imbalance strategies...")
    plain_model, plain_prob = compare_imbalance(
        X_train,
        X_test,
        y_train,
        y_test,
        baseline
    )

    print("\n8. Choosing financial outreach threshold...")
    chosen = choose_threshold(
        y_test,
        plain_prob
    )
    print(chosen)

    print("\n9. Saving logistic regression coefficients...")
    save_coefficients(
        plain_model,
        X
    )

    print("\n10. Generating out-of-fold churn scores...")
    create_churn_scores(
        X,
        y,
        df,
        chosen["threshold"]
    )

    save_json(
        "split_and_baseline.json",
        baseline
    )

    print("\n" + "=" * 55)
    print("PART D COMPLETED")
    print("=" * 55)

    output_files = [
        "split_and_baseline.json",
        "leakage_scan.csv",
        "leakage_model_comparison.csv",
        "model_comparison.csv",
        "imbalance_comparison.csv",
        "threshold_table.csv",
        "chosen_threshold.json",
        "lr_coefficients.csv",
        "churn_scores.csv",
        "churn_scores_summary.json"
    ]

    print("\nGenerated output files:")
    for filename in output_files:
        print("outputs/" + filename)

if __name__ == "__main__":
    main()
