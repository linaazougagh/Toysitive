import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from evaluate import metrics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

X = np.load(DATA / "features.npz")["X"]

df = pd.read_csv(
    DATA / "features_manifest.csv"
)

models = joblib.load(
    ROOT / "models" / "anomaly_models.joblib"
)

test = df[df["split"] == "test"]

results = []

for (category, camera), group in test.groupby(
    ["category", "camera"]
):

    name = f"{category}_C{camera}"

    info = models[name]["localization"]

    patches = X[group.index.to_numpy()].reshape(
        -1, 64, 11
    )

    distances = np.sqrt(
        np.mean(
            ((patches - info["mean"])
             / info["std"]) ** 2,
            axis=2
        )
    )

    scores = distances.max(axis=1)

    result = group.copy()
    result["score"] = scores
    result["threshold"] = info["threshold"]
    result["prediction"] = (
        scores > info["threshold"]
    ).astype(int)

    result["anomaly_patch"] = distances.argmax(axis=1)

    results.append(result)

pred = pd.concat(results, ignore_index=True)

pred.to_csv(
    REPORTS / "patch_predictions.csv",
    index=False
)

result = metrics(pred)

print("\nTOYSITIVE - Patch-based evaluation")

for key, value in result.items():

    if isinstance(value, (float, np.floating)):
        print(f"{key}: {value:.4f}")
    else:
        print(f"{key}: {value}")

pd.DataFrame([result]).to_csv(
    REPORTS / "patch_evaluation_summary.csv",
    index=False
)

print("\nPatch evaluation completed")
