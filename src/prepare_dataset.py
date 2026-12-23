import csv
import json
import zipfile
from pathlib import Path, PurePosixPath
from collections import Counter
import random

RAW = Path("data/raw")
OUTPUT = Path("data/processed/manifest.csv")

categories = ["toy", "toy_brick", "porcelain_doll"]
rows = []

with zipfile.ZipFile(RAW / "realiad_jsons.zip") as annotations:

    for category in categories:

        filename = f"realiad_jsons/{category}.json"
        data = json.loads(annotations.read(filename))

        train = data["train"]
        test = data["test"]

        groups = sorted({
            str(PurePosixPath(item["image_path"]).parent)
            for item in train
        })

        random.Random(42).shuffle(groups)

        val_groups = set(groups[:round(len(groups) * 0.2)])

        with zipfile.ZipFile(RAW / f"{category}.zip") as archive:

            files = set(archive.namelist())

            for official_split, items in [
                ("train", train),
                ("test", test)
            ]:

                for item in items:

                    image = f"{category}/{item['image_path']}"
                    mask = item.get("mask_path")
                    label = int(item["anomaly_class"] != "OK")

                    if mask:
                        mask = f"{category}/{mask}"

                    group = str(
                        PurePosixPath(item["image_path"]).parent
                    )

                    split = official_split

                    if official_split == "train":
                        if label != 0:
                            raise ValueError("Anomaly in training data")

                        if group in val_groups:
                            split = "validation"

                    if image not in files:
                        raise FileNotFoundError(image)

                    if mask and mask not in files:
                        raise FileNotFoundError(mask)

                    rows.append({
                        "category": category,
                        "split": split,
                        "archive": f"{category}.zip",
                        "image_path": image,
                        "mask_path": mask or "",
                        "label": label,
                        "anomaly_class": item["anomaly_class"],
                        "group": group
                    })

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nTOYSITIVE - Dataset ready")
print("Total images:", len(rows))

for key, count in sorted(Counter(
    (r["category"], r["split"], r["label"])
    for r in rows
).items()):
    print(*key, ":", count)

print("\nManifest saved:", OUTPUT)
