import cv2
import numpy as np
import pandas as pd
import zipfile
from pathlib import Path
from contextlib import ExitStack

from preprocess import preprocess, get_camera

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
GRID = 8


def extract_features(image):
    edges = cv2.Canny(image, 50, 150)

    features = []
    patch_size = image.shape[0] // GRID

    for i in range(GRID):
        for j in range(GRID):

            y = i * patch_size
            x = j * patch_size

            patch = image[
                y:y+patch_size,
                x:x+patch_size
            ]

            edge_patch = edges[
                y:y+patch_size,
                x:x+patch_size
            ]

            hist = np.bincount(
                (patch // 32).ravel(),
                minlength=8
            ).astype(np.float32)

            hist /= patch.size

            features.extend(hist)
            features.append(patch.mean() / 255.0)
            features.append(patch.std() / 255.0)
            features.append(
                np.count_nonzero(edge_patch)
                / edge_patch.size
            )

    return np.array(features, dtype=np.float32)


def main():
    df = pd.read_csv(
        DATA / "processed" / "manifest.csv"
    )

    df["camera"] = df["image_path"].apply(get_camera)

    references = {}

    for category in df["category"].unique():
        for camera in df["camera"].unique():

            path = DATA / "references" / (
                f"{category}_C{camera}.png"
            )

            reference = cv2.imread(str(path))

            if reference is None:
                raise FileNotFoundError(path)

            references[(category, camera)] = reference

    all_features = []
    statuses = []

    with ExitStack() as stack:

        archives = {}

        for i, row in enumerate(df.to_dict("records")):

            archive = ROOT / str(row["archive"])

            if not archive.exists():
                archive = DATA / "raw" / archive.name

            if archive not in archives:
                archives[archive] = stack.enter_context(
                    zipfile.ZipFile(archive)
                )

            z = archives[archive]

            member = str(row["image_path"]).replace(
                "\\", "/"
            )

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
                raise ValueError(member)

            image = cv2.resize(image, (256, 256))

            reference = references[
                (row["category"], row["camera"])
            ]

            _, _, filtered, status = preprocess(
                image, reference
            )

            vector = extract_features(filtered)

            all_features.append(vector)
            statuses.append(status)

            if (i + 1) % 500 == 0:
                print(
                    f"Processed: {i+1}/{len(df)}",
                    flush=True
                )

    X = np.stack(all_features)

    df["alignment_status"] = statuses

    np.savez_compressed(
        DATA / "processed" / "features.npz",
        X=X
    )

    df.to_csv(
        DATA / "processed" / "features_manifest.csv",
        index=False
    )

    print("\nTOYSITIVE - Features extracted")
    print("Images:", X.shape[0])
    print("Features per image:", X.shape[1])
    print("Feature matrix:", X.shape)
    print("Finite values:", np.isfinite(X).all())
    print("Saved: data/processed/features.npz")


if __name__ == "__main__":
    main()
