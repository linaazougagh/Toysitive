import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)


def main():

    X = np.load(DATA / "features.npz")["X"]
    df = pd.read_csv(DATA / "features_manifest.csv")

    assert len(X) == len(df)
    assert np.isfinite(X).all()

    trained_models = {}
    results = []

    groups = df.groupby(["category", "camera"])

    for (category, camera), group in groups:

        train_idx = group[
            (group["split"] == "train") &
            (group["label"] == 0)
        ].index.to_numpy()

        val_idx = group[
            (group["split"] == "validation") &
            (group["label"] == 0)
        ].index.to_numpy()

        X_train = X[train_idx]
        X_val = X[val_idx]

        name = f"{category}_C{camera}"

        print(f"\nTraining: {name}", flush=True)
        print("Train:", len(X_train))
        print("Validation:", len(X_val))

        algorithms = {
            "OneClassSVM": make_pipeline(
                StandardScaler(),
                OneClassSVM(
                    kernel="rbf",
                    gamma="scale",
                    nu=0.05
                )
            ),

            "IsolationForest": IsolationForest(
                n_estimators=100,
                contamination="auto",
                random_state=42,
                n_jobs=-1
            )
        }

        trained_models[name] = {
            "category": category,
            "camera": int(camera),
            "algorithms": {}
        }

        for algorithm, model in algorithms.items():

            model.fit(X_train)

            val_scores = -model.score_samples(X_val)

            threshold = float(
                np.quantile(
                    val_scores,
                    0.95,
                    method="higher"
                )
            )

            predictions = (
                val_scores > threshold
            ).astype(int)

            false_positive_rate = float(
                predictions.mean()
            )

            trained_models[name]["algorithms"][
                algorithm
            ] = {
                "model": model,
                "threshold": threshold
            }

            results.append({
                "category": category,
                "camera": camera,
                "algorithm": algorithm,
                "train_images": len(X_train),
                "validation_images": len(X_val),
                "threshold": threshold,
                "validation_fpr": false_positive_rate
            })

            print(
                f"{algorithm}: trained | "
                f"Validation FPR: "
                f"{false_positive_rate:.2%}",
                flush=True
            )

        # Healthy patch statistics for localization
        train_patches = X_train.reshape(-1, 64, 11)
        val_patches = X_val.reshape(-1, 64, 11)

        patch_mean = train_patches.mean(axis=0)

        patch_std = np.maximum(
            train_patches.std(axis=0),
            0.05
        )

        val_distances = np.sqrt(
            np.mean(
                ((val_patches - patch_mean)
                 / patch_std) ** 2,
                axis=2
            )
        )

        patch_threshold = float(
            np.quantile(
                val_distances.max(axis=1),
                0.95,
                method="higher"
            )
        )

        trained_models[name]["localization"] = {
            "mean": patch_mean,
            "std": patch_std,
            "threshold": patch_threshold
        }

    joblib.dump(
        trained_models,
        MODELS / "anomaly_models.joblib",
        compress=3
    )

    pd.DataFrame(results).to_csv(
        REPORTS / "training_summary.csv",
        index=False
    )

    print("\nTOYSITIVE - Training completed")
    print("Groups:", len(trained_models))
    print("Models trained:", len(results))
    print("Saved: models/anomaly_models.joblib")
    print("Saved: reports/training_summary.csv")


if __name__ == "__main__":
    main()
