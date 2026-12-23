import cv2
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
SIZE = 256


def read_image(row):
    archive = ROOT / str(row["archive"])

    if not archive.exists():
        archive = DATA / "raw" / archive.name

    member = str(row["image_path"]).replace("\\", "/")

    with zipfile.ZipFile(archive) as z:
        try:
            content = z.read(member)
        except KeyError:
            content = z.read(
                f'{row["category"]}/{member}'
            )

    image = cv2.imdecode(
        np.frombuffer(content, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError(f"Invalid image: {member}")

    return cv2.resize(image, (SIZE, SIZE))


def get_camera(path):
    match = re.search(r"_C(\d+)_", str(path))

    if not match:
        raise ValueError(f"Camera not found: {path}")

    return int(match.group(1))


def preprocess(image, reference, return_transform=False):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    ref_gray = cv2.cvtColor(
        reference, cv2.COLOR_BGR2GRAY
    )

    warp = np.eye(2, 3, dtype=np.float32)
    aligned = gray.copy()
    used_transform = np.eye(2, 3, dtype=np.float32)

    try:
        correlation, transform = cv2.findTransformECC(
            cv2.medianBlur(ref_gray, 3),
            cv2.medianBlur(gray, 3),
            warp,
            cv2.MOTION_TRANSLATION,
            (
                cv2.TERM_CRITERIA_EPS |
                cv2.TERM_CRITERIA_COUNT,
                50,
                1e-5
            )
        )

        if (
            np.isfinite(correlation)
            and correlation >= 0.6
            and np.linalg.norm(transform[:, 2]) <= 12
        ):
            aligned = cv2.warpAffine(
                gray,
                transform,
                (SIZE, SIZE),
                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                borderMode=cv2.BORDER_REPLICATE
            )
            used_transform = transform.copy()
            status = "Aligned"
        else:
            status = "Original position"

    except cv2.error:
        status = "Alignment skipped"

    filtered = cv2.medianBlur(aligned, 3)

    if return_transform:
        return gray, aligned, filtered, status, used_transform
    return gray, aligned, filtered, status


def main():
    df = pd.read_csv(
        DATA / "processed" / "manifest.csv"
    )

    df["camera"] = df["image_path"].apply(get_camera)

    categories = sorted(df["category"].unique())

    references_dir = DATA / "references"
    references_dir.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(
        len(categories), 5, figsize=(16, 9)
    )

    count = 0

    for i, category in enumerate(categories):

        for camera in sorted(df["camera"].unique()):

            healthy = df[
                (df["category"] == category) &
                (df["camera"] == camera) &
                (df["split"] == "train") &
                (df["label"] == 0)
            ].sort_values("image_path")

            if healthy.empty:
                continue

            reference = read_image(healthy.iloc[0])

            cv2.imwrite(
                str(references_dir /
                    f"{category}_C{camera}.png"),
                reference
            )

            count += 1

            if camera != 1:
                continue

            validation = df[
                (df["category"] == category) &
                (df["camera"] == camera) &
                (df["split"] == "validation") &
                (df["label"] == 0)
            ]

            if validation.empty:
                continue

            image = read_image(validation.iloc[0])

            gray, aligned, filtered, status = preprocess(
                image, reference
            )

            examples = [
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
                cv2.cvtColor(reference, cv2.COLOR_BGR2RGB),
                gray,
                aligned,
                filtered
            ]

            titles = [
                "Original",
                "Healthy reference",
                "Grayscale",
                "Alignment",
                "Median filter"
            ]

            for j, example in enumerate(examples):
                axes[i, j].imshow(example, cmap="gray")
                axes[i, j].set_title(titles[j])
                axes[i, j].axis("off")

            print(f"{category}: {status}")

    fig.suptitle("TOYSITIVE - Image Preprocessing")
    plt.tight_layout()

    output = REPORTS / "preprocessing_examples.png"
    plt.savefig(output, dpi=120)
    plt.close()

    print(f"Healthy references saved: {count}")
    print(f"Report saved: {output}")
    print("Preprocessing demonstration completed")


if __name__ == "__main__":
    main()
