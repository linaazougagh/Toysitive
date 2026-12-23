import cv2
import numpy as np
import pandas as pd
import joblib
import zipfile
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import roc_auc_score
from preprocess import preprocess, read_image
from features import extract_features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"


def localize(image, reference, info):

    _, _, filtered, status, transform = preprocess(
        image, reference,
        return_transform=True
    )

    features = extract_features(filtered).reshape(64, 11)

    scores = np.sqrt(
        np.mean(
            ((features - info["mean"]) /
             info["std"]) ** 2,
            axis=1
        )
    ).reshape(8, 8)

    heatmap = cv2.resize(
        scores, (256, 256),
        interpolation=cv2.INTER_NEAREST
    )

    heatmap = cv2.warpAffine(
        heatmap.reshape(256, 256),
        transform,
        (256, 256),
        flags=cv2.INTER_NEAREST
    )

    predicted_mask = heatmap > info["threshold"]

    normalized = np.clip(
        heatmap / max(info["threshold"], 1e-8) / 2,
        0, 1
    )

    colored = cv2.applyColorMap(
        (normalized * 255).astype(np.uint8),
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(
        image, 0.60, colored, 0.40, 0
    )

    top = np.zeros((8, 8), dtype=np.uint8)
    top.flat[scores.argmax()] = 1

    top = cv2.resize(
        top, (256, 256),
        interpolation=cv2.INTER_NEAREST
    )

    top = cv2.warpAffine(
        top, transform, (256, 256),
        flags=cv2.INTER_NEAREST
    ).astype(bool)

    return heatmap, predicted_mask, overlay, top


def read_mask(row):

    archive = ROOT / str(row["archive"])

    if not archive.exists():
        archive = DATA / "raw" / archive.name

    member = str(row["mask_path"]).replace("\\", "/")

    with zipfile.ZipFile(archive) as z:

        try:
            content = z.read(member)
        except KeyError:
            content = z.read(
                f'{row["category"]}/{member}'
            )

    mask = cv2.imdecode(
        np.frombuffer(content, dtype=np.uint8),
        cv2.IMREAD_GRAYSCALE
    )

    return cv2.resize(
        mask, (256, 256),
        interpolation=cv2.INTER_NEAREST
    ) > 0


def main():

    df = pd.read_csv(
        DATA / "processed" / "features_manifest.csv"
    )

    models = joblib.load(
        ROOT / "models" / "anomaly_models.joblib"
    )

    anomalies = df[
        (df["split"] == "test") &
        (df["label"] == 1) &
        df["mask_path"].notna()
    ]

    samples = pd.concat([
        group.sample(
            n=min(10, len(group)),
            random_state=42
        )
        for _, group in anomalies.groupby(
            ["category", "camera"]
        )
    ])

    records = []
    examples = {}

    for _, row in samples.iterrows():

        category = row["category"]
        name = f'{category}_C{row["camera"]}'

        image = read_image(row)

        reference = cv2.imread(
            str(DATA / "references" / f"{name}.png")
        )

        ground_truth = read_mask(row)

        heatmap, predicted, overlay, top = localize(
            image, reference,
            models[name]["localization"]
        )

        intersection = np.logical_and(
            predicted, ground_truth
        ).sum()

        union = np.logical_or(
            predicted, ground_truth
        ).sum()

        iou = intersection / max(union, 1)

        pixel_auc = roc_auc_score(
            ground_truth.ravel(),
            heatmap.ravel()
        )

        hit = bool(
            np.logical_and(top, ground_truth).any()
        )

        records.append({
            "category": category,
            "camera": row["camera"],
            "image_path": row["image_path"],
            "iou": iou,
            "pixel_auroc": pixel_auc,
            "top_patch_hit": hit
        })

        if category not in examples:
            examples[category] = [
                image,
                reference,
                ground_truth,
                overlay,
                predicted
            ]

        if len(records) % 25 == 0:
            print(
                f"Localized: {len(records)}/{len(samples)}",
                flush=True
            )

    results = pd.DataFrame(records)

    results.to_csv(
        REPORTS / "localization_metrics.csv",
        index=False
    )

    fig, axes = plt.subplots(
        len(examples), 5,
        figsize=(16, 9),
        squeeze=False
    )

    titles = [
        "Inspected toy",
        "Healthy reference",
        "Real defect mask",
        "Anomaly heatmap",
        "Detected regions"
    ]

    for i, (category, images) in enumerate(
        examples.items()
    ):

        for j, image in enumerate(images):

            if image.ndim == 3:
                image = cv2.cvtColor(
                    image, cv2.COLOR_BGR2RGB
                )

            axes[i, j].imshow(image, cmap="gray")
            axes[i, j].set_title(titles[j])
            axes[i, j].axis("off")

    fig.suptitle("TOYSITIVE - Toy Doctor")

    plt.tight_layout()

    plt.savefig(
        REPORTS / "toy_doctor.png",
        dpi=150
    )

    plt.close()

    print("\nTOYSITIVE - Localization evaluation")
    print("Images evaluated:", len(results))
    print("Mean IoU:", round(results["iou"].mean(), 4))
    print(
        "Mean pixel AUROC:",
        round(results["pixel_auroc"].mean(), 4)
    )
    print(
        "Top patch hit rate:",
        round(results["top_patch_hit"].mean(), 4)
    )
    print("Saved: reports/toy_doctor.png")


if __name__ == "__main__":
    main()
