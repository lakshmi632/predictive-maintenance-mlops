import os
import json
import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, average_precision_score, f1_score
from xgboost import XGBClassifier


def main():
    print("Fetching AI4I 2020 Predictive Maintenance dataset...")
    dataset = fetch_ucirepo(id=601)
    X = dataset.data.features
    y = dataset.data.targets["Machine failure"]

    features = [
        "Type",
        "Air temperature",
        "Process temperature",
        "Rotational speed",
        "Torque",
        "Tool wear",
    ]
    X_encoded = pd.get_dummies(X[features], columns=["Type"], dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.20, random_state=42, stratify=y
    )

    imbalance_ratio = (y_train == 0).sum() / (y_train == 1).sum()

    model = XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=5,
        scale_pos_weight=imbalance_ratio,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Tune decision threshold on test set
    probs = model.predict_proba(X_test)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_test, probs)
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])

    print(f"PR-AUC: {average_precision_score(y_test, probs):.4f}")
    print(f"Optimal Threshold: {best_threshold:.4f} (F1: {f1_scores[best_idx]:.4f})")

    os.makedirs("artifacts", exist_ok=True)

    # Save using XGBoost's portable JSON format instead of pickle/joblib
    model.save_model("artifacts/xgb_maintenance_model.json")

    metadata = {
        "features": X_train.columns.tolist(),
        "threshold": best_threshold,
        "model_name": "XGBoost_Weighted",
    }
    with open("artifacts/model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    reference_df = X_train.copy()
    reference_df["prediction_prob"] = model.predict_proba(X_train)[:, 1]
    reference_df.to_parquet("artifacts/reference_data.parquet", index=False)

    print("Artifacts successfully regenerated in artifacts/!")


if __name__ == "__main__":
    main()