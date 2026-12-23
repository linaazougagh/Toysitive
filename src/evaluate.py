import numpy as np
import pandas as pd
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

ALGORITHMS = ["OneClassSVM", "IsolationForest"]


def metrics(data):

    y = data["label"]
    p = data["prediction"]

    tn, fp, fn, tp = confusion_matrix(
        y, p, labels=[0, 1]
    ).ravel()

    aucs = []

    for _, group in data.groupby(
        ["category", "camera"]
    ):
        if group["label"].nunique() == 2:
            aucs.append(
                roc_auc_score(
                    group["label"],
                    group["score"]
                )
            )

    return {
        "images": len(data),
        "accuracy": accuracy_score(y, p),
        "precision": precision_score(
            y, p, zero_division=0
        ),
        "recall": recall_score(
            y, p, zero_division=0
        ),
        "f1": f1_score(y, p, zero_division=0),
        "auroc_macro": np.mean(aucs) if aucs else np.nan,
        "false_positive_rate": fp / max(tn + fp, 1),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


def main():

    X = np.load(DATA / "features.npz")["X"]

    df = pd.read_csv(
        DATA / "features_manifest.csv"
    )

    models = joblib.load(
        ROOT / "models" / "anomaly_models.joblib"
    )

    test = df[df["split"] == "test"]
    predictions = []

    for (category, camera), group in test.groupby(
        ["category", "camera"]
    ):

        name = f"{category}_C{camera}"
        X_test = X[group.index.to_numpy()]

        for algorithm in ALGORITHMS:

            info = models[name]["algorithms"][algorithm]

            model = info["model"]
            threshold = info["threshold"]

            scores = -model.score_samples(X_test)

            result = group.copy()
            result["algorithm"] = algorithm
            result["score"] = scores
            result["threshold"] = threshold
            result["prediction"] = (
                scores > threshold
            ).astype(int)

            predictions.append(result)

    pred = pd.concat(predictions, ignore_index=True)

    pred.to_csv(
        REPORTS / "test_predictions.csv",
        index=False
    )

    summary = []

    for algorithm, group in pred.groupby("algorithm"):

        result = {
            "algorithm": algorithm,
            **metrics(group)
        }

        summary.append(result)

        print(f"\n=== {algorithm} ===")

        for key, value in result.items():
            if isinstance(value, (float, np.floating)):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        REPORTS / "evaluation_summary.csv",
        index=False
    )

    by_category = []

    for (algorithm, category), group in pred.groupby(
        ["algorithm", "category"]
    ):

        by_category.append({
            "algorithm": algorithm,
            "category": category,
            **metrics(group)
        })

    pd.DataFrame(by_category).to_csv(
        REPORTS / "evaluation_by_category.csv",
        index=False
    )

    by_view = []

    for (algorithm, category, camera), group in pred.groupby(
        ["algorithm", "category", "camera"]
    ):

        by_view.append({
            "algorithm": algorithm,
            "category": category,
            "camera": camera,
            **metrics(group)
        })

    pd.DataFrame(by_view).to_csv(
        REPORTS / "evaluation_by_view.csv",
        index=False
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    for ax, algorithm in zip(axes, ALGORITHMS):

        group = pred[pred["algorithm"] == algorithm]

        matrix = confusion_matrix(
            group["label"],
            group["prediction"],
            labels=[0, 1]
        )

        display = ConfusionMatrixDisplay(
            matrix,
            display_labels=["Normal", "Anomaly"]
        )

        display.plot(
            ax=ax,
            cmap="Blues",
            colorbar=False
        )

        ax.set_title(algorithm)

    fig.suptitle("TOYSITIVE - Confusion Matrices")

    plt.tight_layout()

    plt.savefig(
        REPORTS / "confusion_matrices.png",
        dpi=150
    )

    plt.close()

    columns = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auroc_macro"
    ]

    ax = summary_df.set_index("algorithm")[columns].T.plot(
        kind="bar",
        figsize=(11, 6),
        color=["#16a34a", "#2563eb"],
        rot=0
    )

    ax.set_ylim(0, 1.05)
    ax.set_title("TOYSITIVE - Model Comparison")
    ax.set_ylabel("Score")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f")

    plt.tight_layout()

    plt.savefig(
        REPORTS / "model_comparison.png",
        dpi=150
    )

    plt.close()

    print("\nTOYSITIVE - Evaluation completed")
    print("Results saved in reports/")


if __name__ == "__main__":
    main()
