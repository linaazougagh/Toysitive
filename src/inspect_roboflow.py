import json
import zipfile
import random
from collections import Counter
from pathlib import PurePosixPath
from io import BytesIO

from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

archive = "data/raw/toys.v1i.coco.zip"

with zipfile.ZipFile(archive) as z:

    json_files = [
        n for n in z.namelist()
        if n.endswith("_annotations.coco.json")
    ]

    print("Annotation files:", len(json_files))

    samples = []
    total = 0

    for path in json_files:

        data = json.loads(z.read(path))

        categories = {
            c["id"]: c["name"]
            for c in data["categories"]
        }

        counts = Counter(
            categories[a["category_id"]]
            for a in data["annotations"]
        )

        labels = {}

        for annotation in data["annotations"]:

            labels.setdefault(
                annotation["image_id"], []
            ).append(
                categories[annotation["category_id"]]
            )

        print("\nFile:", path)
        print("Images:", len(data["images"]))
        print("Categories:", categories)
        print("Annotations:", dict(counts))

        total += len(data["images"])

        if "train" in path.lower():

            folder = PurePosixPath(path).parent

            for img in data["images"]:

                member = str(folder / img["file_name"])

                samples.append((
                    member,
                    ", ".join(set(labels.get(img["id"], [])))
                ))

    print("\nTotal images:", total)

    random.seed(42)
    selected = random.sample(
        samples, min(20, len(samples))
    )

    fig, axes = plt.subplots(4, 5, figsize=(15, 12))

    for ax in axes.flat:
        ax.axis("off")

    for ax, (member, label) in zip(axes.flat, selected):

        image = Image.open(
            BytesIO(z.read(member))
        ).convert("RGB")

        ax.imshow(image)
        ax.set_title(label)
        ax.axis("off")

    fig.suptitle("TOYSITIVE - Real Children's Toys")

    plt.tight_layout()

    plt.savefig(
        "reports/roboflow_preview.png",
        dpi=120
    )

    plt.close()

print("Preview saved: reports/roboflow_preview.png")
