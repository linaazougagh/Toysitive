"""TOYSITIVE — exporte les vraies données du pipeline dans l'interface de soutenance (HTML autonome).

Lancer depuis le dossier TOYSITIVE, après src/train_sujet16.py :
    python src/export_soutenance.py
Produit soutenance/TOYSITIVE_soutenance.html : s'ouvre dans un navigateur, sans serveur ni internet.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import toysitive_vision as tv  # noqa: E402

LAB = ROOT / "reports" / "sujet16"
OUT = ROOT / "soutenance"


def b64(rgb, size=None, quality=82):
    # On convertit les images en couleur si nécessaire, puis en JPEG encodé en base64 pour les intégrer à la page.
    img = rgb if rgb.ndim == 3 else cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    if size:
        h, w = img.shape[:2]
        s = size / max(h, w)
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def main():
    # On charge le moteur déjà entraîné ; aucune nouvelle phase d’apprentissage ici.
    bundle = joblib.load(ROOT / "models" / "sujet16_engine.joblib")
    engine = bundle["engine"]
    summary = json.loads((LAB / "summary.json").read_text(encoding="utf-8"))
    archive = next((ROOT / "data" / "raw").glob("*LEAN*TRONIC*.zip"))
    images, df = tv.load_lean(archive)

    items = []
    # On prépare les 75 photos de validation et de test disponibles dans l’interface HTML.
    for i in np.where(df.split != "train")[0]:
        row, image = df.iloc[i], images[i]
        # Chaque analyse exécute les quatre phases dans Python avant l’export.
        res = engine.inspect(image)
        l, t, r, _ = res["box"]
        k = tv.SIZE / (r - l)
        # On convertit les annotations dans les coordonnées du recadrage pour la révélation du vrai défaut.
        boxes = [[(x - l) * k, (y - t) * k, w * k, h * k] for x, y, w, h in row.boxes]
        photo = np.asarray(image.convert("RGB")).copy()
        cv2.rectangle(photo, (max(l, 0), max(t, 0)), (min(r, photo.shape[1] - 1), min(res["box"][3], photo.shape[0] - 1)),
                      (37, 125, 224), 5)
        orb, n_orb = tv.draw_keypoints(res["gray"], "ORB", (37, 125, 224))
        sift, n_sift = tv.draw_keypoints(res["gray"], "SIFT", (244, 114, 48))
        # On conserve le score, la carte des zones, les images des étapes et la vérité terrain dans un dictionnaire.
        items.append({
            "id": len(items), "name": Path(row.path).name.split("_png")[0].replace("_", " "),
            "split": row.split, "label": int(row.label), "defect": tv.FRENCH[row.defect],
            "score": round(res["score"], 3), "vp": res["viewpoint"], "align": res["alignment"],
            "inliers": res["inliers"], "norb": n_orb, "nsift": n_sift,
            "z": np.round(res["zmap"], 2).tolist(), "search": res["search"].astype(int).tolist(),
            "top": list(res["top_cell"]), "top3": [list(c) for c in res["top3"]],
            "boxes": [[round(v, 1) for v in b] for b in boxes],
            "img": {"photo": b64(photo, 300), "crop": b64(res["crop"]), "gray": b64(res["gray"]),
                    "ref": b64(res["reference"]), "aligned": b64(res["aligned"]), "orb": b64(orb),
                    "sift": b64(sift), "grid": b64(tv.draw_grid(cv2.cvtColor(res["gray"], cv2.COLOR_GRAY2RGB), tv.LOC_GRID))},
        })
        print(f"\r{len(items)} photos", end="", flush=True)

    # Points de vue : la photo saine la plus représentative de chaque groupe.
    model = engine.model
    # La vue représentative est la photo saine la plus proche du centre de son groupe K-means.
    Z = model.view_scaler.transform(engine.view_X)
    viewpoints = []
    for c, centre in enumerate(model.kmeans.cluster_centers_):
        idx = np.where(engine.clusters == c)[0]
        best = idx[np.argmin(((Z[idx] - centre) ** 2).sum(axis=1))]
        viewpoints.append({"img": b64(engine.reference_image(best)), "n": int(len(idx))})

    rot = np.where((df.split == "train") & df.rotated)[0][:4]
    straight = np.where((df.split != "train") & (df.label == 0))[0][:4]
    bias = {"rotated": [b64(np.asarray(images[i]), 260) for i in rot],
            "straight": [b64(np.asarray(images[i]), 260) for i in straight]}

    def records(name):
        return pd.read_csv(LAB / name).to_dict(orient="records")

    # On regroupe les analyses, seuils, graphiques et vérifications pour le démonstrateur.
    data = {"items": items, "threshold": engine.threshold, "quantile": engine.quantile,
            "calibration": [round(float(v), 3) for v in engine.calibration],
            "summary": summary, "benchmark": records("benchmark.csv"), "kcurve": records("k_curve.csv"),
            "ablation": records("ablation.csv"), "perDefect": records("par_defaut.csv"),
            "viewpoints": viewpoints, "bias": bias, "grid": tv.LOC_GRID, "size": tv.SIZE,
            "verif": json.loads((LAB / "verification.json").read_text(encoding="utf-8"))
                     if (LAB / "verification.json").exists() else None}   # src/verif_protocole.py
    # Les données deviennent du JSON intégré dans le template HTML ; elles sont lues par JavaScript.
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    template = (OUT / "template.html").read_text(encoding="utf-8")
    html = template.replace("/*__TOYSITIVE_DATA__*/null", payload)
    target = OUT / "TOYSITIVE_soutenance.html"
    # L’interface finale s’ouvre dans le navigateur sans exécuter Python : les analyses sont précalculées.
    target.write_text(html, encoding="utf-8")
    print(f"\nÉcrit : {target} ({target.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
