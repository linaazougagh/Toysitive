"""TOYSITIVE — vérifications du protocole d'évaluation (le modèle final n'est PAS réentraîné ni modifié).

1. Séparation des données : aucune photo d'évaluation ne doit être une copie d'une photo d'entraînement.
2. Résultats séparés sur « valid » et « test ».
3. Sélection honnête : choisir k (points de vue) et la variante sur VALID seulement, juger sur TEST.
4. 0,74 (retenu) contre 0,77 (alignement avant extraction) : bootstrap apparié de la différence.
5. Choix du seuil : effet du quantile, et seuil fixé sur valid puis appliqué à test.
6. Recommandation à trois niveaux (vert / orange / rouge) : répartition des 75 photos.

Lancer depuis le dossier TOYSITIVE :  python src/verif_protocole.py   → reports/sujet16/verification.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import toysitive_vision as tv  # noqa: E402

OUT = ROOT / "reports" / "sujet16"
QUANTILE, K_FINAL = 0.8, 6
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


def auc(y, s):
    return float(roc_auc_score(y, s))


def boot_ci(y, s, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = [auc(y[i], s[i]) for i in (np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
                                       for _ in range(n))]
    return [float(v) for v in np.percentile(vals, [2.5, 97.5])]


def paired(y, a, b, n=5000, seed=1):
    """Différence AUROC(b) − AUROC(a) sur les mêmes rééchantillonnages."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    d = []
    for _ in range(n):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        d.append(auc(y[i], b[i]) - auc(y[i], a[i]))
    d = np.array(d)
    return {"difference": auc(y, b) - auc(y, a), "ic95": [float(v) for v in np.percentile(d, [2.5, 97.5])],
            "part_ou_b_gagne": float((d > 0).mean())}


def main():
    archive = next((ROOT / "data" / "raw").glob("*LEAN*TRONIC*.zip"))
    # On réutilise le même jeu de données et le même prétraitement que dans le script d’entraînement.
    images, df = tv.load_lean(archive)
    tr = (df.split == "train").to_numpy()
    ev = ~tr
    ed = df[ev].reset_index(drop=True)
    y = ed.label.to_numpy()
    # La validation (50 photos) et le test (25 photos) sont maintenant analysés séparément.
    is_val = (ed.split == "valid").to_numpy()
    groups = df.origin.to_numpy()
    log(f"{tr.sum()} train · valid {is_val.sum()} ({(y[is_val] == 0).sum()} saines) · "
        f"test {(~is_val).sum()} ({(y[~is_val] == 0).sum()} saines)")

    preps = [tv.prepare(im) for im in images]
    grays = [p["gray"] for p in preps]
    view_X = np.stack([tv.zone_features(p["rgb"], p["gray"]) for p in preps])
    sift = np.stack([tv.dense_sift(g) for g in grays])
    log("descripteurs extraits")

    # ------------------------------------------------------------ 1. séparation (doublons ?)
    # Pour chaque photo d'évaluation : la photo d'entraînement la plus ressemblante (SIFT dense),
    # puis alignement ORB + RANSAC et écart moyen de pixels. Référence « vrai doublon » : deux versions
    # augmentées (rotation Roboflow) d'une même photo source dans l'entraînement.
    def aligned_gap(i, j):
        M, _, _ = tv.align(grays[i], grays[j])
        a = tv.warp(grays[i], M).astype(float)
        b = grays[j].astype(float)
        m = (a > 0)[20:-20, 20:-20]
        return float(np.abs(a[20:-20, 20:-20] - b[20:-20, 20:-20])[m].mean())

    tr_idx, ev_idx = np.where(tr)[0], np.where(ev)[0]
    Xn = sift / np.linalg.norm(sift, axis=1, keepdims=True)
    # Les vecteurs normalisés permettent de comparer les images par similarité cosinus.
    sim = Xn[ev_idx] @ Xn[tr_idx].T
    eval_gaps = [aligned_gap(i, tr_idx[np.argmax(sim[n])]) for n, i in enumerate(ev_idx)]
    # Doublons de référence : même nom source dans le train, paire la plus ressemblante.
    ref_gaps = []
    for name, idx in pd.Series(tr_idx).groupby(groups[tr_idx]):
        idx = idx.to_numpy()
        if len(idx) < 2:
            continue
        s = Xn[idx] @ Xn[idx].T
        np.fill_diagonal(s, -1)
        a, b = np.unravel_index(np.argmax(s), s.shape)
        ref_gaps.append(aligned_gap(idx[a], idx[b]))
    ref_gaps = np.array(ref_gaps)
    # On définit un niveau de ressemblance à partir des copies augmentées connues ; ce contrôle ne garantit pas l’indépendance des objets.
    dup_level = float(np.percentile(ref_gaps, 90))      # 90 % des vrais doublons sont sous ce niveau
    eval_gaps = np.array(eval_gaps)
    # Même contrôle entre valid et test.
    v_idx, t_idx = ev_idx[is_val], ev_idx[~is_val]
    s_vt = Xn[t_idx] @ Xn[v_idx].T
    vt_gaps = np.array([aligned_gap(i, v_idx[np.argmax(s_vt[n])]) for n, i in enumerate(t_idx)])
    separation = {
        "ecart_doublons_reference_mediane": float(np.median(ref_gaps)), "niveau_doublon": dup_level,
        "paires_reference": int(len(ref_gaps)),
        "eval_vs_train_ecart_min": float(eval_gaps.min()), "eval_vs_train_ecart_median": float(np.median(eval_gaps)),
        "eval_suspects": int((eval_gaps <= dup_level).sum()),
        "test_vs_valid_ecart_min": float(vt_gaps.min()), "test_suspects": int((vt_gaps <= dup_level).sum()),
        "noms_sources_communs_train_eval": int(ed.origin.isin(set(groups[tr])).sum()),
    }
    log(f"séparation : {separation}")

    # ------------------------------------------------------------ 2-4. scores par configuration
    def run(X, k):
        return tv.make_model("OneClassSVM", k).fit(view_X[tr], X[tr]).score(view_X[ev], X[ev])

    # On reproduit les scores pour les huit nombres de groupes afin de vérifier le choix de k.
    scores = {k: run(sift, k) for k in range(1, 9)}
    log("k = 1..8 calculés")
    clean = np.where(tr & ~df.rotated.to_numpy())[0]
    vs = StandardScaler().fit(view_X[clean])
    _, nbr = NearestNeighbors(n_neighbors=6).fit(vs.transform(view_X[clean])).kneighbors(vs.transform(view_X))
    aligned = []
    for i in range(len(df)):
        ref = next(clean[j] for j in nbr[i] if groups[clean[j]] != groups[i] or not tr[i])
        M, _, _ = tv.align(grays[i], grays[ref])
        aligned.append(tv.warp(grays[i], M))
    s_align = run(np.stack([tv.dense_sift(g) for g in aligned]), K_FINAL)
    log("variante alignée calculée")

    final = scores[K_FINAL]

    def split_auc(s):
        return {"tout": auc(y, s), "valid": auc(y[is_val], s[is_val]), "test": auc(y[~is_val], s[~is_val])}

    per_split = {"retenu_k6": {**split_auc(final), "ic95_valid": boot_ci(y[is_val], final[is_val]),
                               "ic95_test": boot_ci(y[~is_val], final[~is_val])},
                 "aligne_k6": split_auc(s_align)}
    k_rows = [{"k": k, **split_auc(scores[k])} for k in range(1, 9)]
    # Ici, k est choisi sur l’AUROC de validation, puis évalué sur le test : k=6.
    k_valid = max(k_rows, key=lambda r: r["valid"])["k"]
    best_variant_valid = "aligne_k6" if per_split["aligne_k6"]["valid"] > per_split["retenu_k6"]["valid"] else "retenu_k6"
    selection = {"k_choisi_sur_valid": int(k_valid), "auroc_test_k_choisi_sur_valid": auc(y[~is_val], scores[k_valid][~is_val]),
                 "auroc_test_k6": auc(y[~is_val], final[~is_val]), "auroc_test_k1": auc(y[~is_val], scores[1][~is_val]),
                 "variante_choisie_sur_valid": best_variant_valid,
                 "plateau_k3_k8": [min(r["tout"] for r in k_rows if r["k"] >= 3), max(r["tout"] for r in k_rows if r["k"] >= 3)]}
    # Bootstrap apparié : on compare les deux variantes sur les mêmes photos, en estimant l’incertitude du gain.
    comparaison = paired(y, final, s_align)
    comparaison["auroc_retenu"], comparaison["auroc_aligne"] = auc(y, final), auc(y, s_align)
    log(f"0,74 vs 0,77 : {comparaison}")

    # ------------------------------------------------------------ 5. seuil
    h = final[y == 0]
    seuils = []
    # On observe l’effet d’un seuil plus bas ou plus haut sur les défauts manqués et les fausses alertes.
    for q in (0.7, 0.8, 0.9, 0.95):
        thr = float(np.quantile(h, q))
        seuils.append({"quantile": q, "seuil": thr, "defauts_detectes": int((final[y == 1] > thr).sum()),
                       "defauts": int((y == 1).sum()), "rappel": float((final[y == 1] > thr).mean()),
                       "fausses_alertes_loo": int(tv.leave_one_out_alarms(h, q).sum()), "sains": int(len(h))})
    # Vérification plus rigoureuse : seuil fixé sur les 11 saines de validation, sans utiliser le test.
    thr_v = float(np.quantile(final[is_val & (y == 0)], QUANTILE))
    tmask = ~is_val
    # On applique ce seuil fixe aux 25 photos de test pour obtenir des métriques séparées.
    seuil_valid_test = {"seuil_fixe_sur_valid": thr_v, "photos_saines_valid": int((is_val & (y == 0)).sum()),
                        "test_defauts_detectes": int((final[tmask & (y == 1)] > thr_v).sum()),
                        "test_defauts": int((tmask & (y == 1)).sum()),
                        "test_fausses_alertes": int((final[tmask & (y == 0)] > thr_v).sum()),
                        "test_sains": int((tmask & (y == 0)).sum())}

    # ------------------------------------------------------------ 6. recommandation trois niveaux
    thr = float(np.quantile(h, QUANTILE))
    # Rouge = score supérieur au maximum sain de calibration ; ce n’est pas un niveau de danger.
    red = float(h.max())        # rouge : plus éloigné du sain que TOUS les jouets sains de calibration
    level = np.where(final <= thr, "vert", np.where(final <= red, "orange", "rouge")).astype(object)
    hi = np.where(y == 0)[0]
    for n, i in enumerate(hi):            # jouets sains : seuils recalculés sans eux (leave-one-out)
        others = np.delete(h, n)
        t_i, r_i = np.quantile(others, QUANTILE), others.max()
        level[i] = "vert" if final[i] <= t_i else ("orange" if final[i] <= r_i else "rouge")
    reco = {"seuil_orange": thr, "seuil_rouge": red,
            "repartition": {lab: {c: int(((level == c) & (y == (lab == "defaut"))).sum()) for c in ("vert", "orange", "rouge")}
                            for lab in ("sain", "defaut")}}
    by_type = (ed.assign(niveau=level).groupby(["defect", "niveau"]).size().unstack(fill_value=0)
               .reindex(columns=["vert", "orange", "rouge"], fill_value=0))
    by_type.index = [tv.FRENCH[d] for d in by_type.index]
    reco["par_type"] = by_type.to_dict(orient="index")

    result = {"separation": separation, "splits": {"valid": int(is_val.sum()), "valid_sains": int((is_val & (y == 0)).sum()),
                                                   "test": int((~is_val).sum()), "test_sains": int((~is_val & (y == 0)).sum())},
              "par_split": per_split, "k_par_split": k_rows, "selection_valid": selection,
              "comparaison_074_077": comparaison, "seuils": seuils, "seuil_valid_test": seuil_valid_test,
              "recommandation": reco, "verif_reproduction_auroc": auc(y, final), "duree_secondes": round(time.time() - t0)}
    # Export des conclusions du protocole, sans modifier le moteur sauvegardé.
    (OUT / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log("écrit : reports/sujet16/verification.json")
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
