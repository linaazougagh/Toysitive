"""TOYSITIVE — Sujet 16 : apprentissage, évaluation et figures sur la voiture LEAN TRONIC.

Lancer depuis le dossier TOYSITIVE :
    python src/train_sujet16.py

Produit :
    models/sujet16_engine.joblib        détecteur final utilisé par l'application
    reports/sujet16/*.csv, *.png        tableaux et figures de l'AI Lab
    reports/sujet16/summary.json        chiffres clés
Aucune photo avec défaut n'est utilisée pour apprendre ni pour fixer le seuil :
les défauts servent uniquement à l'évaluation finale.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import toysitive_vision as tv  # noqa: E402
from train_lean import features as v3_features  # noqa: E402  (descripteurs de la version 3)

# Configuration finale de la soutenance : RootSIFT dense, One-Class SVM et six groupes de vues.
FINAL = {"features": "SIFT dense (grille 8×8)", "algorithm": "OneClassSVM", "k": 6}
QUANTILE = 0.8      # seuil : 80 % des jouets sains acceptés (un défaut manqué coûte plus qu'une vérification)
K_RANGE = range(1, 9)
ALGOS = {"OneClassSVM": "One-Class SVM", "IsolationForest": "Isolation Forest"}

# Palette validée (dataviz) : bleu / orange, encre et grilles discrètes, fond clair.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRIDC, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRIDC, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 13,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.8, "font.size": 11,
    "legend.frameon": False, "legend.labelcolor": INK,
})


# ------------------------------------------------------------------------------- utilitaires
def bootstrap_ci(y, s, n=2000, seed=0):
    # Le bootstrap rééchantillonne les photos saines et défectueuses pour estimer l’incertitude de l’AUROC.
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = [roc_auc_score(y[b], s[b]) for b in
            (np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(n))]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def evaluate(name, scores, y, **extra):
    lo, hi = bootstrap_ci(y, scores)
    return {"configuration": name, **extra, "auroc": roc_auc_score(y, scores), "ic95_bas": lo, "ic95_haut": hi}


def to_crop(box_xywh, crop_box):
    # On convertit les coordonnées du rectangle annoté vers le recadrage 160 × 160.
    l, t, r, _ = crop_box
    s = tv.SIZE / (r - l)
    x, y, w, h = box_xywh
    return (x - l) * s, (y - t) * s, w * s, h * s


def cell_hits(box, cells):
    bx, by, bw, bh = box
    # Une cellule compte comme correcte si elle intersecte un rectangle réel de défaut (pas une IoU).
    hits = []
    for i, j in cells:
        x0, y0 = j * tv.CELL, i * tv.CELL
        hits.append(min(x0 + tv.CELL, bx + bw) > max(x0, bx) and min(y0 + tv.CELL, by + bh) > max(y0, by))
    return hits


def save(fig, name):
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------- programme
def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    archive = args.archive or next((ROOT / "data" / "raw").glob("*LEAN*TRONIC*.zip"), None)
    if archive is None:
        raise FileNotFoundError("Placer le ZIP LEAN TRONIC dans data/raw.")
    OUT = ROOT / "reports" / "sujet16"
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)

    # ---------------------------------------------------------------- données
    # Chargement du dataset LEAN TRONIC, avec filtrage des photos saines pour l’entraînement.
    images, df = tv.load_lean(archive)
    # Les masques booléens distinguent les 258 images d’apprentissage des 75 images hors entraînement.
    tr = (df.split == "train").to_numpy()
    ev = ~tr
    y = df.label.to_numpy()[ev]
    groups = df.origin.to_numpy()
    unrot = tr & ~df.rotated.to_numpy()
    # Vérification importante : aucune image défectueuse ne doit entrer dans l’apprentissage.
    if df.label[tr].any():
        raise ValueError("L'entraînement doit contenir uniquement des photos saines.")
    log(f"{tr.sum()} photos saines d'entraînement ({df.rotated[tr].mean():.0%} pivotées), "
        f"{ev.sum()} photos d'évaluation ({(y == 0).sum()} saines, {(y == 1).sum()} avec défaut, "
        f"{df.rotated[ev].mean():.0%} pivotées)")

    # ---------------------------------------------------------------- phase 1 + 2
    # Phase 1 : recadrage et filtre médian de toutes les photos, sans entraîner un modèle.
    preps = [tv.prepare(im) for im in images]
    grays = [p["gray"] for p in preps]
    # Phase 2 : histogrammes par zones, utilisés pour décrire le point de vue.
    view_X = np.stack([tv.zone_features(p["rgb"], p["gray"]) for p in preps])
    fit_idx = np.where(tr)[0]
    # Phase 2 : on compare quatre représentations. Les dictionnaires visuels sont appris sur le train uniquement.
    feats = {
        "Histogrammes par zones": view_X,
        "SIFT dense (grille 8×8)": np.stack([tv.dense_sift(g) for g in grays]),
        "ORB · sac de mots visuels": tv.BagOfVisualWords("ORB").fit([grays[i] for i in fit_idx]).transform(grays),
        "SIFT · sac de mots visuels": tv.BagOfVisualWords("SIFT").fit([grays[i] for i in fit_idx]).transform(grays),
    }
    log("descripteurs extraits : " + ", ".join(f"{k} ({v.shape[1]})" for k, v in feats.items()))

    # Variante « alignement avant extraction » : chaque photo recalée sur la photo saine
    # non pivotée la plus proche (jamais elle-même ni une copie de la même source).
    # On teste aussi une variante où les photos sont alignées avant de calculer les descripteurs.
    clean = np.where(unrot)[0]
    vs = StandardScaler().fit(view_X[clean])
    _, nbr = NearestNeighbors(n_neighbors=6).fit(vs.transform(view_X[clean])).kneighbors(vs.transform(view_X))
    aligned, methods = [], []
    for i in range(len(df)):
        ref = next(clean[j] for j in nbr[i] if groups[clean[j]] != groups[i] or not tr[i])
        M, method, _ = tv.align(grays[i], grays[ref])
        aligned.append(tv.warp(grays[i], M))
        methods.append(method)
    align_counts = pd.Series(methods).value_counts().to_dict()
    feats_aligned = {
        "SIFT dense (grille 8×8)": np.stack([tv.dense_sift(g) for g in aligned]),
        "SIFT · sac de mots visuels": tv.BagOfVisualWords("SIFT").fit([aligned[i] for i in fit_idx]).transform(aligned),
    }
    log(f"alignement : {align_counts}")

    # ---------------------------------------------------------------- phase 3 : comparaison
    def run(X, algorithm, k, train_mask=tr):
        # Le modèle est ajusté uniquement sur train_mask, puis évalue les images hors entraînement.
        model = tv.make_model(algorithm, k).fit(view_X[train_mask], X[train_mask])
        return model.score(view_X[ev], X[ev])

    rows = []
    v3 = np.stack([v3_features(im) for im in images])
    for algorithm in ALGOS:
        rows.append(evaluate("Version 3 du projet (descripteurs train_lean, un seul modèle)",
                             run(v3, algorithm, 1), y, famille="Version 3", algorithme=ALGOS[algorithm],
                             mode="Un seul modèle", k=1))
    # On compare les descripteurs, les deux algorithmes et les configurations avec ou sans groupes de vues.
    for fname, X in feats.items():
        for algorithm in ALGOS:
            for k in (1, FINAL["k"]):
                mode = "Un seul modèle" if k == 1 else f"Experts par point de vue (k={k})"
                rows.append(evaluate(f"{fname} · {mode}", run(X, algorithm, k), y, famille=fname,
                                     algorithme=ALGOS[algorithm], mode=mode, k=k))
    bench = pd.DataFrame(rows)
    bench.to_csv(OUT / "benchmark.csv", index=False)
    log("comparaison des descripteurs terminée")

    final_X = feats[FINAL["features"]]
    algo = FINAL["algorithm"]
    # Une ablation retire ou modifie une composante (groupes, rotations, alignement) pour observer son effet.
    ablation = [
        evaluate("Configuration retenue", run(final_X, algo, FINAL["k"]), y),
        evaluate("Sans experts (un seul modèle)", run(final_X, algo, 1), y),
        evaluate("Un seul modèle, sans les photos pivotées", run(final_X, algo, 1, unrot), y),
        evaluate("Experts, sans les photos pivotées", run(final_X, algo, FINAL["k"], unrot), y),
        evaluate("Experts + alignement ORB avant extraction",
                 run(feats_aligned["SIFT dense (grille 8×8)"], algo, FINAL["k"]), y),
        evaluate("SIFT sac de mots + alignement ORB, un seul modèle",
                 run(feats_aligned["SIFT · sac de mots visuels"], algo, 1), y),
    ]
    ablation = pd.DataFrame(ablation)
    ablation.to_csv(OUT / "ablation.csv", index=False)

    curve = []
    # On teste les valeurs de k de 1 à 8. Ces résultats agrègent validation et test et restent exploratoires.
    for fname in ("SIFT dense (grille 8×8)", "Histogrammes par zones"):
        for algorithm in ALGOS:
            for k in K_RANGE:
                s = run(feats[fname], algorithm, k)
                lo, hi = bootstrap_ci(y, s, n=1000)
                curve.append({"famille": fname, "algorithme": ALGOS[algorithm], "k": k,
                              "auroc": roc_auc_score(y, s), "ic95_bas": lo, "ic95_haut": hi})
    curve = pd.DataFrame(curve)
    curve.to_csv(OUT / "k_curve.csv", index=False)
    log("courbe du nombre de points de vue terminée")

    # ---------------------------------------------------------------- modèle final
    train_preps = [preps[i] for i in fit_idx]
    # Phase 3 : entraînement du moteur final sur les 258 photos saines.
    engine = tv.AnomalyEngine(algo, FINAL["k"]).fit(train_preps, groups[tr])
    eval_idx = np.where(ev)[0]
    scores = engine.model.score(view_X[ev], final_X[ev])
    # Seuil : photos SAINES jamais vues à l'entraînement ; les défauts n'y participent pas.
    # Les fausses alertes sont estimées en leave-one-out (chaque photo saine jugée sans elle).
    # Le seuil de démonstration est calculé sur les 15 saines de validation + test (calibration exploratoire).
    engine.calibrate(scores[y == 0], QUANTILE)
    # Phase 4 : un score supérieur au seuil déclenche une alerte ; sinon aucune anomalie visible détectée.
    pred = scores > engine.threshold
    pred[y == 0] = tv.leave_one_out_alarms(scores[y == 0], QUANTILE)
    # VN : sain reconnu, FP : fausse alerte, FN : défaut manqué, VP : défaut détecté.
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    # L’AUROC mesure le classement des photos par score, indépendamment du seuil de décision.
    auc = roc_auc_score(y, scores)
    auc_lo, auc_hi = bootstrap_ci(y, scores)
    ev_df = df[ev].reset_index(drop=True).assign(score=scores, alerte=pred.astype(int))
    per_defect = (ev_df.groupby("defect").agg(photos=("alerte", "size"), alertes=("alerte", "sum"))
                  .assign(taux=lambda d: d.alertes / d.photos).reset_index())
    per_defect["type"] = per_defect.defect.map(tv.FRENCH)
    per_defect.to_csv(OUT / "par_defaut.csv", index=False)
    log(f"modèle final : AUROC {auc:.3f} [{auc_lo:.2f}–{auc_hi:.2f}], seuil {engine.threshold:.2f}, "
        f"rappel {tp / (tp + fn):.2f}, fausses alertes {fp}/{fp + tn}")

    # ---------------------------------------------------------------- phase 4 : localisation
    loc_rows, examples = [], []
    # On évalue la localisation uniquement sur les photos défectueuses avec une annotation disponible.
    for n, i in enumerate(eval_idx):
        row = df.iloc[i]
        if row.label != 1 or not row.boxes:
            continue
        res = engine.inspect(images[i])
        boxes = [to_crop(b, res["box"]) for b in row.boxes]
        top = res["top3"]
        # Zone n°1 : la cellule la plus suspecte touche-t-elle un rectangle annoté ?
        hit1 = any(cell_hits(b, top[:1])[0] for b in boxes)
        # Top 3 : au moins une des trois cellules proposées touche-t-elle le défaut ?
        hit3 = any(any(cell_hits(b, top)) for b in boxes)
        # Hasard : une case tirée au sort parmi les mêmes cases autorisées (sur le jouet, hors bord).
        allowed = [tuple(c) for c in np.argwhere(res["search"])]
        n_ok = len(allowed)
        n_hit = sum(any(h) for h in zip(*[cell_hits(b, allowed) for b in boxes]))
        rand1 = n_hit / n_ok
        rand3 = 1 - np.prod([max(n_ok - n_hit - q, 0) / (n_ok - q) for q in range(min(3, n_ok))])
        loc_rows.append({"photo": row.path, "type": tv.FRENCH[row.defect], "zone_1_correcte": hit1,
                         "top3_correct": hit3, "hasard_1_zone": rand1, "hasard_3_zones": rand3,
                         "cases_autorisees": n_ok, "score": scores[n], "alerte": bool(pred[n])})
        examples.append((res, boxes, row))
    loc = pd.DataFrame(loc_rows)
    loc.to_csv(OUT / "localisation.csv", index=False)
    log(f"localisation : zone n°1 correcte {loc.zone_1_correcte.mean():.0%} "
        f"(hasard {loc.hasard_1_zone.mean():.0%}), top-3 {loc.top3_correct.mean():.0%}")

    # Sauvegarde du moteur entraîné pour que l’interface puisse le réutiliser sans réentraînement.
    joblib.dump({"engine": engine, "config": FINAL, "trained_on": int(tr.sum()),
                 "dataset": archive.name, "created": time.strftime("%Y-%m-%d %H:%M"),
                 "scope": "Une seule voiture de construction bleue (LEAN TRONIC), fond contrôlé."},
                ROOT / "models" / "sujet16_engine.joblib", compress=3)

    # ---------------------------------------------------------------- figures
    v3_ocsvm = run(v3, "OneClassSVM", 1)
    figures(df, images, tr, ev, y, bench, curve, ablation, scores, v3_ocsvm, engine, pred, per_defect,
            examples, preps, aligned)

    # Les chiffres de cette section sont exportés dans summary.json pour le rapport et le démonstrateur.
    summary = {
        "dataset": {"entrainement_sain": int(tr.sum()), "entrainement_non_pivote": int(unrot.sum()),
                    "part_pivotee_entrainement": float(df.rotated[tr].mean()),
                    "part_pivotee_evaluation": float(df.rotated[ev].mean()),
                    "evaluation": int(ev.sum()), "evaluation_saines": int((y == 0).sum()),
                    "evaluation_defauts": int((y == 1).sum())},
        "configuration": FINAL,
        "calibration": {"quantile": QUANTILE, "photos_saines": int((y == 0).sum()),
                        "methode": "quantile des scores de photos saines hors entraînement ; "
                                   "fausses alertes en leave-one-out"},
        "final": {"auroc": auc, "ic95": [auc_lo, auc_hi], "seuil": engine.threshold,
                  "rappel": tp / (tp + fn), "taux_fausses_alertes": fp / (fp + tn),
                  "exactitude_equilibree": 0.5 * (tp / (tp + fn) + tn / (tn + fp)),
                  "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "version3": {"auroc": float(roc_auc_score(y, v3_ocsvm)), "ic95": list(bootstrap_ci(y, v3_ocsvm))},
        "localisation": {"photos": len(loc), "zone_1": float(loc.zone_1_correcte.mean()),
                         "hasard_zone_1": float(loc.hasard_1_zone.mean()),
                         "top3": float(loc.top3_correct.mean()), "hasard_top3": float(loc.hasard_3_zones.mean())},
        "alignement": {str(k): int(v) for k, v in align_counts.items()},
        "duree_secondes": round(time.time() - t0),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log("terminé : models/sujet16_engine.joblib et reports/sujet16/")


# ------------------------------------------------------------------------------- figures
def figures(df, images, tr, ev, y, bench, curve, ablation, scores, v3_scores, engine, pred, per_defect,
            examples, preps, aligned):
    # 1. Biais d'augmentation : photos d'entraînement pivotées, photos de test droites.
    rot = np.where(tr & df.rotated.to_numpy())[0][:4]
    straight = np.where(ev & (df.label == 0).to_numpy())[0][:4]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.4))
    for ax, i in zip(axes[0], rot):
        ax.imshow(images[i]); ax.axis("off")
    for ax, i in zip(axes[1], straight):
        ax.imshow(images[i]); ax.axis("off")
    axes[0, 0].set_title(f"Entraînement : {df.rotated[tr].mean():.0%} des photos saines pivotées (coins noirs)",
                         loc="left", fontsize=12)
    axes[1, 0].set_title(f"Évaluation : {df.rotated[ev].mean():.0%} de photos pivotées", loc="left", fontsize=12)
    fig.suptitle("Biais découvert dans les données Roboflow", x=0.01, ha="left", fontweight="bold")
    save(fig, "biais_rotation.png")

    # 2. Comparaison des descripteurs (One-Class SVM et Isolation Forest).
    for algo_label, fname in (("One-Class SVM", "comparaison_ocsvm.png"), ("Isolation Forest", "comparaison_if.png")):
        b = bench[(bench.algorithme == algo_label) & (bench.famille != "Version 3")]
        fams = list(dict.fromkeys(b.famille))
        fig, ax = plt.subplots(figsize=(10, 5.2))
        yy = np.arange(len(fams))
        base = 0.35
        for off, (mode_key, colour, label) in zip((0.2, -0.2), (
                ("Un seul", ORANGE, "Un seul modèle pour toutes les vues"),
                ("Experts", BLUE, f"Un expert par point de vue (k={FINAL['k']})"))):
            sub = b[b["mode"].str.startswith(mode_key)].set_index("famille").loc[fams]
            ax.barh(yy + off, sub.auroc - base, left=base, height=0.36, color=colour, label=label, zorder=2)
            ax.errorbar(sub.auroc, yy + off, xerr=[sub.auroc - sub.ic95_bas, sub.ic95_haut - sub.auroc],
                        fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, alpha=0.45, zorder=3)
            for v, yv in zip(sub.auroc, yy + off):
                ax.text(v - 0.006, yv, f"{v:.2f}", va="center", ha="right", fontsize=10, color=SURFACE,
                        fontweight="bold", zorder=4)
        v3 = bench[(bench.famille == "Version 3") & (bench.algorithme == algo_label)].auroc.iloc[0]
        ax.axvline(0.5, color=MUTED, linestyle=":", linewidth=1.2, zorder=1)
        ax.axvline(v3, color=INK, linestyle="--", linewidth=1.2, zorder=1)
        ax.text(0.5, -0.62, "hasard ", ha="right", va="center", fontsize=9, color=MUTED)
        ax.text(v3, -0.62, f" version 3 : {v3:.2f}", ha="left", va="center", fontsize=9, color=INK)
        ax.set_yticks(yy, fams)
        ax.set_ylim(-0.8, len(fams) - 0.45)
        ax.set_xlim(base, 1.0)
        ax.set_xlabel("AUROC (0,5 = hasard, 1 = parfait) · traits fins : intervalle de confiance 95 % (bootstrap)")
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{algo_label} : quel descripteur sépare le mieux sain et défaut ?")
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2)
        save(fig, fname)

    # 3. Nombre de points de vue.
    fig, ax = plt.subplots(figsize=(9, 4.6))
    sub = curve[curve.famille == FINAL["features"]]
    for algo_label, colour in (("One-Class SVM", BLUE), ("Isolation Forest", ORANGE)):
        c = sub[sub.algorithme == algo_label]
        if algo_label == "One-Class SVM":
            ax.fill_between(c.k, c.ic95_bas, c.ic95_haut, color=colour, alpha=0.10, linewidth=0)
        ax.plot(c.k, c.auroc, color=colour, linewidth=2, marker="o", markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate(algo_label, (c.k.iloc[-1], c.auroc.iloc[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=10)
    ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=":")
    ax.text(1, 0.51, "hasard", color=MUTED, fontsize=9)
    ax.axvline(FINAL["k"], color=MUTED, linewidth=1, linestyle="--")
    ax.text(FINAL["k"] + 0.08, 0.53, f"k retenu = {FINAL['k']}", color=MUTED, fontsize=9)
    ax.set_xticks(list(K_RANGE))
    ax.set_xlim(0.7, 9.6)
    ax.set_ylim(0.45, 0.95)
    ax.set_xlabel("Nombre de points de vue (experts) · 1 = un seul modèle")
    ax.set_ylabel("AUROC")
    ax.set_title("SIFT dense : l'AUROC monte dès qu'on sépare les points de vue")
    ax.text(0.99, 0.02, "bande bleue : IC 95 % (One-Class SVM)", transform=ax.transAxes, ha="right",
            fontsize=9, color=MUTED)
    save(fig, "points_de_vue.png")

    # 4. Courbe ROC finale vs version 3.
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for s, colour, label in ((scores, BLUE, "Version 4 (sujet 16)"), (v3_scores, ORANGE, "Version 3")):
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, color=colour, linewidth=2, drawstyle="steps-post",
                label=f"{label} · AUROC {roc_auc_score(y, s):.2f}")
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":")
    fpr_op = pred[y == 0].mean()
    tpr_op = pred[y == 1].mean()
    ax.plot(fpr_op, tpr_op, "o", color=BLUE, markersize=9, markeredgecolor=SURFACE, markeredgewidth=2)
    ax.annotate("seuil retenu", (fpr_op, tpr_op), xytext=(10, -14), textcoords="offset points", fontsize=10)
    ax.set_xlabel("Taux de fausses alertes (jouets sains)")
    ax.set_ylabel("Taux de défauts détectés")
    ax.set_title("Courbe ROC · 75 photos d'évaluation")
    ax.legend(loc="lower right")
    ax.set_aspect("equal")
    save(fig, "roc.png")

    # 5. Matrice de confusion au seuil retenu.
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=18, fontweight="bold",
                color=SURFACE if v > cm.max() * 0.55 else INK)
    ax.set_xticks([0, 1], ["Pas d'alerte", "Alerte"])
    ax.set_yticks([0, 1], ["Sain", "Défaut"])
    ax.set_xlabel("Décision du modèle")
    ax.set_ylabel("Vérité (annotation)")
    ax.grid(False)
    ax.set_title("Matrice de confusion")
    save(fig, "confusion.png")

    # 6. Détection par type de défaut.
    d = per_defect.sort_values("taux")
    fig, ax = plt.subplots(figsize=(8, 3.8))
    colours = [MUTED if t == "correcto" else BLUE for t in d.defect]
    ax.barh(d.type, d.taux, color=colours, height=0.6)
    for yv, (v, a, n) in enumerate(zip(d.taux, d.alertes, d.photos)):
        ax.text(v + 0.01, yv, f"{v:.0%}  ({a}/{n})", va="center", fontsize=10, color=INK)
    ax.set_xlim(0, 1.15)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Part des photos qui déclenchent une alerte (gris : jouets sains = fausses alertes)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Quels défauts sont détectés ?")
    save(fig, "par_defaut.png")

    # 7. Exemples de localisation.
    picks = sorted(examples, key=lambda e: -e[0]["score"])[:8]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.6))
    for ax, (res, boxes, row) in zip(axes.ravel(), picks):
        ax.imshow(tv.heat_overlay(res["crop"], res["zmap"]))
        for bx, by, bw, bh in boxes:
            ax.add_patch(Rectangle((bx, by), bw, bh, fill=False, edgecolor=AQUA, linewidth=2, linestyle="--"))
        i, j = res["top_cell"]
        ax.add_patch(Rectangle((j * tv.CELL, i * tv.CELL), tv.CELL, tv.CELL, fill=False, edgecolor=BLUE, linewidth=2.5))
        ax.set_title(tv.FRENCH[row.defect], fontsize=11, loc="left")
        ax.set_xlim(0, tv.SIZE); ax.set_ylim(tv.SIZE, 0); ax.axis("off")
    fig.suptitle("Carte des zones suspectes · pointillés : annotation réelle · carré bleu : zone n°1 du modèle",
                 x=0.01, ha="left", fontweight="bold")
    save(fig, "localisation_exemples.png")

    # 8. Les quatre phases sur un exemple.
    def quality(e):                       # un exemple où la zone n°1 tombe sur le vrai défaut, si possible
        hit = any(cell_hits(b, [e[0]["top_cell"]])[0] for b in e[1])
        return (hit, e[0]["anomaly"], e[0]["score"])
    res, boxes, row = max(examples, key=quality)
    orb_img, n_orb = tv.draw_keypoints(res["gray"], "ORB", (37, 125, 224))
    sift_img, n_sift = tv.draw_keypoints(res["gray"], "SIFT", (244, 114, 48))
    panels = [
        ("1 · Recadrage", res["crop"]), ("1 · Filtre médian", res["gray"]),
        ("1 · Référence saine", res["reference"]), ("1 · Alignement " + res["alignment"], res["aligned"]),
        (f"2 · ORB ({n_orb} points)", orb_img), (f"2 · SIFT ({n_sift} points)", sift_img),
        ("2 · Grille SIFT dense 8×8", tv.draw_grid(cv2_rgb(res["gray"]), tv.LOC_GRID)),
        ("4 · Zones suspectes", tv.draw_cell(tv.heat_overlay(res["crop"], res["zmap"]), res["top_cell"],
                                            colour=(37, 125, 224))),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.6))
    for ax, (title, im) in zip(axes.ravel(), panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(title, fontsize=11, loc="left")
        ax.axis("off")
    fig.suptitle(f"Pipeline du sujet 16 sur une photo test · {tv.FRENCH[row.defect]} · "
                 f"score {res['score']:.1f} (seuil {res['threshold']:.1f})", x=0.01, ha="left", fontweight="bold")
    save(fig, "pipeline_exemple.png")


def cv2_rgb(gray):
    return np.repeat(gray[..., None], 3, axis=2)


if __name__ == "__main__":
    main()
