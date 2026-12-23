"""TOYSITIVE — moteur de détection d'anomalies visuelles (Sujet 16).

Les quatre phases demandées, sans réseau de neurones :

1. Prétraitement      recadrage automatique du jouet, filtre médian 3x3,
                      alignement spatial ORB + RANSAC (repli ECC) sur une photo saine de référence.
2. Caractéristiques   histogrammes d'intensité par zones, descripteurs locaux SIFT (grille dense)
                      et ORB / SIFT en sacs de mots visuels.
3. Apprentissage      One-Class SVM et Isolation Forest appris sur des photos SAINES uniquement,
                      un « expert » par point de vue (regroupement KMeans des photos saines).
4. Reconnaissance     score d'anomalie normalisé, seuil calibré sur du sain seulement,
                      carte des zones suspectes par comparaison aux références saines alignées.
"""
from __future__ import annotations

import io
import json
import zipfile
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

# Paramètres fixes du pipeline : taille de l’image et dimensions des grilles.
SIZE = 160          # côté du recadrage de travail, en pixels
GRID = 4            # grille des histogrammes par zones (4 x 4) : décrit aussi le point de vue
LOC_GRID = 8        # grille des descripteurs SIFT denses et de la carte d'anomalie (8 x 8)
ZONE_DIM = 41       # longueur du descripteur d'une zone
CELL = SIZE // LOC_GRID

CLASSES = {1: "correcto", 2: "falta parabrisas", 3: "falta paragolpes delantero",
           4: "falta paragolpes trasero", 5: "falta rueda"}
FRENCH = {"correcto": "Sain", "falta parabrisas": "Pare-brise manquant",
          "falta paragolpes delantero": "Pare-chocs avant manquant",
          "falta paragolpes trasero": "Pare-chocs arrière manquant", "falta rueda": "Roue manquante"}


# =============================================================================== données
def is_rotated(image: Image.Image) -> bool:
    """Vrai si la photo porte les coins noirs d'une rotation d'augmentation (Roboflow ±15°)."""
    a = np.asarray(image.convert("L"))
    return any(c.mean() < 20 for c in (a[:8, :8], a[:8, -8:], a[-8:, :8], a[-8:, -8:]))


def load_lean(archive):
    """Voiture LEAN TRONIC (COCO). L'entraînement ne garde que les photos saines."""
    # On conserve les images en mémoire et leurs informations dans un tableau séparé.
    images, rows = [], []
    with zipfile.ZipFile(archive) as z:
        for split in ("train", "valid", "test"):
            # Les annotations COCO donnent la liste des fichiers, des catégories et des rectangles annotés.
            data = json.loads(z.read(f"{split}/_annotations.coco.json"))
            anns = defaultdict(list)
            for a in data["annotations"]:
                anns[a["image_id"]].append(a)
            for info in data["images"]:
                labels = {a["category_id"] for a in anns[info["id"]]}
                # On ignore les photos ambiguës (aucune classe ou plusieurs classes).
                if len(labels) != 1:
                    continue
                c = next(iter(labels))
                # La classe 1 = jouet sain. Le train ne contient que cette classe ; les défauts restent hors entraînement.
                if c not in CLASSES or (split == "train" and c != 1):
                    continue
                path = f"{split}/{info['file_name']}"
                image = Image.open(io.BytesIO(z.read(path))).convert("RGB")
                boxes = [a["bbox"] for a in anns[info["id"]]
                         if c != 1 and a.get("bbox") and a["bbox"][2] > 0 and a["bbox"][3] > 0]
                images.append(image)
                rows.append(dict(split=split, path=path, label=int(c != 1), defect=CLASSES[c],
                                 origin=info.get("extra", {}).get("name", info["file_name"].split(".rf.")[0]),
                                 rotated=is_rotated(image), boxes=boxes))
    return images, pd.DataFrame(rows)


# =============================================================================== phase 1
def crop_toy(image: Image.Image):
    """Recadrage carré autour de la plus grande région colorée (le jouet). Renvoie (RGB, boîte)."""
    rgb = np.asarray(image.convert("RGB"))
    # Les pixels où les canaux R, V et B diffèrent de plus de 40 sont considérés comme colorés.
    mask = (rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2)) > 40
    # La dilatation réunit les pixels proches, puis label identifie les régions connexes.
    mask = ndi.binary_dilation(mask, iterations=3)
    labels, n = ndi.label(mask)
    box = None
    if n:
        counts = np.bincount(labels.ravel())
        # On ignore le fond (étiquette 0) pour garder la plus grande région colorée.
        counts[0] = 0
        ys, xs = np.where(labels == counts.argmax())
        if len(xs):
            cx, cy = (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2
            # On ajoute une marge de 30 % autour du jouet pour ne pas couper ses pièces.
            side = max(8, int(round(max(xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min()) * 1.30)))
            l, t = int(round(cx - side / 2)), int(round(cy - side / 2))
            box = (l, t, l + side, t + side)
    if box is None:                         # aucun jouet coloré trouvé : carré central
        side = min(image.width, image.height)
        l, t = (image.width - side) // 2, (image.height - side) // 2
        box = (l, t, l + side, t + side)
    l, t, r, b = box
    pad = max(0, -l, -t, r - image.width, b - image.height)
    if pad:                                 # bords répétés : le recadrage reste carré
        rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    crop = rgb[t + pad:b + pad, l + pad:r + pad]
    # Toutes les photos auront la même taille : 160 × 160 pixels.
    return cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA), box


def denoise(rgb):
    """Filtre médian 3 x 3 ; renvoie l'image couleur filtrée et ses niveaux de gris."""
    # Le filtre médian remplace chaque pixel par la médiane de son voisinage 3 × 3.
    rgb = cv2.medianBlur(rgb, 3)
    # La conversion en gris conserve une seule intensité par pixel pour les descripteurs.
    return rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def prepare(image: Image.Image):
    # Cette fonction regroupe recadrage, réduction du bruit et conversion en gris.
    crop, box = crop_toy(image)
    rgb, gray = denoise(crop)
    return {"crop": crop, "box": box, "rgb": rgb, "gray": gray}


# ORB détecte des points d’intérêt et produit des descripteurs binaires ; Hamming compare ces bits.
_ORB = cv2.ORB_create(nfeatures=600, scaleFactor=1.2, nlevels=6, edgeThreshold=15, patchSize=15)
_MATCHER = cv2.BFMatcher(cv2.NORM_HAMMING)


def align(gray, ref_gray):
    """Similarité (rotation, échelle, translation) qui amène `gray` sur `ref_gray`.

    ORB + test du ratio de Lowe + RANSAC ; si ORB échoue, ECC euclidien ; sinon identité.
    Renvoie (M 2x3, méthode, nombre d'appariements retenus).
    """
    # On cherche des points caractéristiques sur les deux photos : inspectée et saine.
    kp1, d1 = _ORB.detectAndCompute(gray, None)
    kp2, d2 = _ORB.detectAndCompute(ref_gray, None)
    if d1 is not None and d2 is not None and len(kp1) >= 8 and len(kp2) >= 8:
        # Le test du ratio conserve un appariement si le meilleur voisin est nettement meilleur que le second.
        good = [m for m, *rest in _MATCHER.knnMatch(d1, d2, k=2)
                if rest and m.distance < 0.8 * rest[0].distance]
        if len(good) >= 8:
            src = np.float32([kp1[m.queryIdx].pt for m in good])
            dst = np.float32([kp2[m.trainIdx].pt for m in good])
            # RANSAC estime une transformation à partir des correspondances cohérentes et écarte les mauvaises.
            M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                     ransacReprojThreshold=4.0, maxIters=3000)
            if M is not None and inliers is not None and inliers.sum() >= 8:
                scale = float(np.hypot(M[0, 0], M[1, 0]))
                angle = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
                # On limite la taille, la rotation et le déplacement : un alignement excessif serait peu crédible.
                if 0.8 <= scale <= 1.25 and abs(angle) <= 25 and np.abs(M[:, 2]).max() <= SIZE * 0.25:
                    return M.astype(np.float32), "ORB + RANSAC", int(inliers.sum())
    try:
        w = np.eye(2, 3, dtype=np.float32)
        # Si ORB échoue, ECC cherche une transformation qui maximise la similarité des intensités.
        cc, w = cv2.findTransformECC(ref_gray, gray, w, cv2.MOTION_EUCLIDEAN,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), None, 5)
        angle = float(np.degrees(np.arctan2(w[1, 0], w[0, 0])))
        if cc >= 0.5 and abs(angle) <= 25 and np.abs(w[:, 2]).max() <= SIZE * 0.25:
            return cv2.invertAffineTransform(w).astype(np.float32), "ECC", 0
    except cv2.error:
        pass
    # Si les deux méthodes échouent, l’identité laisse la photo inchangée.
    return np.eye(2, 3, dtype=np.float32), "Sans alignement", 0


def warp(img, M, inverse=False):
    # On applique la matrice 2 × 3 ; inverse=True sert à retrouver les coordonnées de l’image initiale.
    flags = cv2.INTER_LINEAR | (cv2.WARP_INVERSE_MAP if inverse else 0)
    return cv2.warpAffine(img, M, (SIZE, SIZE), flags=flags, borderMode=cv2.BORDER_REPLICATE)


# =============================================================================== phase 2
def zone_features(rgb, gray, grid=GRID):
    """Par zone : histogrammes d'intensité, de saturation, de teinte, d'orientation du gradient."""
    # HSV sépare teinte et saturation ; le gris décrit l’intensité lumineuse.
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL)
    g = gray.astype(np.float32) / 255
    # Les gradients mesurent les variations d’intensité ; leur orientation décrit les contours.
    gy, gx = np.gradient(g)
    mag = np.hypot(gx, gy)
    ang = ((np.arctan2(gy, gx) % np.pi) * 9 / np.pi).astype(int).clip(0, 8)
    step = SIZE // grid
    out = []
    # Avec grid=4, la photo est découpée en 16 zones de 40 × 40 pixels.
    for i in range(grid):
        for j in range(grid):
            sl = np.s_[i * step:(i + 1) * step, j * step:(j + 1) * step]
            p, sat, hue = g[sl], hsv[sl][..., 1], hsv[sl][..., 0]
            n = p.size
            # On résume les orientations et leurs intensités par un histogramme à 9 classes.
            hog = np.bincount(ang[sl].ravel(), mag[sl].ravel(), 9)
            # Chaque zone produit 8 + 8 + 12 + 9 + 4 = 41 valeurs. Au total : 16 × 41 = 656.
            out.append(np.r_[np.histogram(p, 8, (0, 1))[0] / n,
                             np.histogram(sat, 8, (0, 256))[0] / n,
                             np.histogram(hue[sat > 60], 12, (0, 256))[0] / n,
                             hog / (hog.sum() + 1e-8),
                             p.mean(), p.std(), mag[sl].mean(), (sat > 60).mean()])
    return np.concatenate(out).astype(np.float32)


_SIFT = cv2.SIFT_create()


def dense_sift_cells(gray, grid=LOC_GRID):
    """Un descripteur SIFT (RootSIFT) au centre de chaque zone d'une grille fixe : (grid², 128)."""
    # Avec grid=8, on place un point SIFT au centre de chacune des 64 cases.
    step = SIZE / grid
    kps = [cv2.KeyPoint(float((j + .5) * step), float((i + .5) * step), float(step * 1.5))
           for i in range(grid) for j in range(grid)]
    # SIFT calcule un descripteur de 128 valeurs pour chaque point fixé sur la grille.
    _, desc = _SIFT.compute(gray, kps)
    # RootSIFT : on normalise chaque histogramme par sa somme puis on applique la racine carrée.
    return np.sqrt(desc / (desc.sum(axis=1, keepdims=True) + 1e-8)).astype(np.float32)


def dense_sift(gray):
    # On aplatit la matrice 64 × 128 : un vecteur de 8 192 caractéristiques par photo.
    return dense_sift_cells(gray).ravel()


def keypoints(gray, kind):
    """Points d'intérêt ORB ou SIFT et leurs descripteurs (ORB : bits dépliés en 0/1)."""
    if kind == "ORB":
        kp, d = _ORB.detectAndCompute(gray, None)
        d = np.unpackbits(d, axis=1).astype(np.float32) if d is not None else np.zeros((0, 256), np.float32)
    else:
        kp, d = _SIFT.detectAndCompute(gray, None)
        d = (np.sqrt(d / (d.sum(axis=1, keepdims=True) + 1e-8)).astype(np.float32)
             if d is not None else np.zeros((0, 128), np.float32))
    return kp, d


class BagOfVisualWords:
    """Dictionnaire visuel (KMeans) appris sur les photos saines + pyramide spatiale 1x1 et 2x2."""

    def __init__(self, kind, words=64, seed=42):
        self.kind, self.words, self.seed = kind, words, seed

    def fit(self, grays):
        desc = np.vstack([keypoints(g, self.kind)[1] for g in grays])
        # Le dictionnaire de 64 mots visuels est appris à partir des descripteurs des images saines.
        self.codebook = MiniBatchKMeans(self.words, random_state=self.seed, n_init=3, batch_size=2048).fit(desc)
        return self

    def transform_one(self, gray):
        kp, desc = keypoints(gray, self.kind)
        # On combine un histogramme global et quatre histogrammes de quadrants : 5 × 64 = 320 valeurs.
        hist = np.zeros((5, self.words), np.float32)
        if len(desc):
            w = self.codebook.predict(desc)
            pts = np.float32([k.pt for k in kp])
            cell = np.minimum((pts // (SIZE / 2)).astype(int), 1)
            np.add.at(hist[0], w, 1)
            np.add.at(hist[1:], (cell[:, 1] * 2 + cell[:, 0], w), 1)
        hist /= hist.sum(axis=1, keepdims=True) + 1e-8
        return np.sqrt(hist).ravel()

    def transform(self, grays):
        return np.stack([self.transform_one(g) for g in grays])


# =============================================================================== phase 3
def make_detector(algorithm, nu=0.05):
    """Pas d'ACP : elle garderait le point de vue (forte variance) et jetterait le petit défaut."""
    # StandardScaler met les caractéristiques sur une échelle comparable ; One-Class SVM apprend la frontière du sain.
    if algorithm == "OneClassSVM":
        return make_pipeline(StandardScaler(), OneClassSVM(kernel="rbf", gamma="scale", nu=nu))
    # Isolation Forest est le modèle comparatif : 200 arbres isolent les observations atypiques.
    return make_pipeline(StandardScaler(), IsolationForest(n_estimators=200, random_state=42, n_jobs=1))


class GlobalDetector:
    """Un seul détecteur pour toutes les vues (approche initiale du projet)."""

    def __init__(self, algorithm):
        self.algorithm = algorithm

    def fit(self, view_X, X):
        # Version de comparaison : un seul modèle pour toutes les vues.
        self.model = make_detector(self.algorithm).fit(X)
        s = -self.model.score_samples(X)
        self.mu, self.sd = float(s.mean()), float(s.std() + 1e-8)
        return self

    def assign(self, view_X):
        return np.zeros(len(view_X), int)

    def score(self, view_X, X):
        return (-self.model.score_samples(X) - self.mu) / self.sd


class ViewpointExperts:
    """Un détecteur One-Class par point de vue ; score = écart à SON sain, en écarts-types."""

    def __init__(self, algorithm, k, seed=42):
        self.algorithm, self.k, self.seed = algorithm, k, seed

    def fit(self, view_X, X):
        # Les histogrammes de 656 valeurs regroupent les vues ; ils ne sont pas les 8 192 valeurs SIFT du détecteur.
        self.view_scaler = StandardScaler().fit(view_X)
        # K-means sépare les photos saines en k groupes (k=6 dans la configuration finale).
        self.kmeans = KMeans(self.k, n_init=10, random_state=self.seed).fit(self.view_scaler.transform(view_X))
        self.experts = []
        for c in range(self.k):
            # Chaque groupe entraîne son propre modèle sur les vecteurs RootSIFT de ses images saines.
            idx = self.kmeans.labels_ == c
            model = make_detector(self.algorithm).fit(X[idx])
            # On inverse le score de scikit-learn : plus le nouveau score est grand, plus l’image est atypique.
            s = -model.score_samples(X[idx])
            self.experts.append((model, float(s.mean()), float(s.std() + 1e-8)))
        return self

    def assign(self, view_X):
        return self.kmeans.predict(self.view_scaler.transform(view_X))

    def score(self, view_X, X):
        clusters = self.assign(view_X)
        out = np.zeros(len(X))
        for c, (model, mu, sd) in enumerate(self.experts):
            idx = clusters == c
            if idx.any():
                # Score normalisé = (score brut − moyenne du sain) / écart-type du sain du même groupe.
                out[idx] = (-model.score_samples(X[idx]) - mu) / sd
        return out


def make_model(algorithm, k):
    return GlobalDetector(algorithm) if k == 1 else ViewpointExperts(algorithm, k)


def healthy_threshold(healthy_scores, quantile=0.8):
    """Seuil = quantile des scores de photos SAINES jamais vues à l'entraînement.

    Aucun défaut n'intervient. 0,8 : pour trier des dons, une vérification en trop coûte
    moins cher qu'un défaut manqué.
    """
    # Le quantile 0,8 fixe le seuil au 80e percentile des scores sains de calibration, pas sur les défauts.
    return float(np.quantile(np.asarray(healthy_scores), quantile))


def leave_one_out_alarms(healthy_scores, quantile=0.8):
    """Fausses alertes estimées honnêtement : chaque photo saine est jugée par un seuil calculé sans elle."""
    s = np.asarray(healthy_scores)
    # Pour évaluer les fausses alertes, chaque image saine est comparée à un seuil calculé sans elle.
    return np.array([s[i] > healthy_threshold(np.delete(s, i), quantile) for i in range(len(s))])


def search_mask(crop):
    """Cases où chercher le défaut : sur le jouet (zone colorée élargie), hors bord de l'image.

    Le bord du recadrage est du fond et porte les artefacts de l'alignement.
    """
    # Le masque limite la recherche des écarts à la région du jouet et écarte les bords du recadrage.
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    toy = cv2.dilate((hsv[..., 1] > 60).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(np.float32)
    mask = cv2.resize(toy, (LOC_GRID, LOC_GRID), interpolation=cv2.INTER_AREA) > 0.2
    inner = np.zeros_like(mask)
    inner[1:-1, 1:-1] = True
    return (mask & inner) if (mask & inner).any() else inner


# =============================================================================== moteur complet
def encode_jpeg(rgb):
    return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def decode_jpeg(data):
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


class AnomalyEngine:
    """Détecteur final : SIFT dense + experts One-Class SVM par point de vue + carte des zones."""

    def __init__(self, algorithm="OneClassSVM", k=6, n_refs=3):
        self.algorithm, self.k, self.n_refs = algorithm, k, n_refs

    # ------------------------------------------------------------------ apprentissage
    def fit(self, preps, groups):
        groups = np.asarray(groups)
        # On sauvegarde les descripteurs de vue et les descripteurs denses des photos d’entraînement.
        self.view_X = np.stack([zone_features(p["rgb"], p["gray"]) for p in preps])
        self.X = np.stack([dense_sift(p["gray"]) for p in preps])
        # Ce moteur appelle les six experts de One-Class SVM (configuration finale).
        self.model = make_model(self.algorithm, self.k).fit(self.view_X, self.X)
        self.threshold, self.calibration, self.quantile = None, None, None
        self.clusters = self.model.assign(self.view_X)
        self.groups = groups
        self.ref_gray = np.stack([p["gray"] for p in preps])
        self.ref_jpeg = [encode_jpeg(p["crop"]) for p in preps]
        # Statistiques « saines » de la carte : chaque photo saine comparée à ses voisines saines.
        # Les cartes de référence saines sont construites sans comparer une photo avec sa propre source.
        maps = [self._distance_map(p["gray"], self._neighbours(self.X[i], self.clusters[i], groups[i]))[0]
                for i, p in enumerate(preps)]
        maps = np.stack([self._cells(m) for m in maps])
        self.map_mu = np.zeros((self.k if self.k > 1 else 1, LOC_GRID, LOC_GRID), np.float32)
        self.map_sd = np.ones_like(self.map_mu)
        for c in range(self.map_mu.shape[0]):
            m = maps[self.clusters == c]
            # Moyenne et écart-type des écarts locaux habituels, cellule par cellule et groupe par groupe.
            self.map_mu[c] = m.mean(axis=0)
            self.map_sd[c] = np.maximum(m.std(axis=0), 0.02)
        return self

    def calibrate(self, healthy_scores, quantile=0.8):
        """Fixe le seuil à partir de photos SAINES jamais vues à l'entraînement."""
        # La calibration est une étape distincte de l’apprentissage ; elle règle la décision binaire.
        self.calibration = np.asarray(healthy_scores, dtype=float)
        self.quantile = quantile
        self.threshold = healthy_threshold(self.calibration, quantile)
        return self

    def scores(self, preps):
        view = np.stack([zone_features(p["rgb"], p["gray"]) for p in preps])
        X = np.stack([dense_sift(p["gray"]) for p in preps])
        return self.model.score(view, X)

    # ------------------------------------------------------------------ outils
    def _neighbours(self, x, cluster, exclude_group=None):
        # On recherche les références saines dans le même groupe de vues.
        idx = np.where(self.clusters == cluster)[0]
        if exclude_group is not None:
            idx = idx[self.groups[idx] != exclude_group]
        if len(idx) == 0:                   # repli : toutes les photos saines d'autres sources
            idx = np.where(self.groups != exclude_group)[0]
        # La distance euclidienne au carré entre vecteurs SIFT permet de classer les références proches.
        d = ((self.X[idx] - x) ** 2).sum(axis=1)
        return idx[np.argsort(d)[:self.n_refs]]

    def _distance_map(self, gray, refs):
        """Écart local (SIFT par zone) avec chaque référence alignée ; minimum sur les références."""
        maps, details = [], []
        for r in refs:
            # Pour la localisation seulement, on aligne la photo inspectée sur chaque référence choisie.
            M, method, inliers = align(gray, self.ref_gray[r])
            cells = dense_sift_cells(warp(gray, M))
            # On mesure la distance entre les descripteurs correspondants des 64 cellules.
            d = np.linalg.norm(cells - dense_sift_cells(self.ref_gray[r]), axis=1).reshape(LOC_GRID, LOC_GRID)
            full = cv2.resize(d.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
            maps.append(warp(full, M, inverse=True))      # retour dans le repère de la photo inspectée
            details.append({"index": int(r), "M": M, "method": method, "inliers": inliers})
        # On garde le plus petit écart pour chaque position : une référence saine différente ne suffit pas à créer un défaut.
        return np.min(maps, axis=0), details

    @staticmethod
    def _cells(full):
        return cv2.resize(full, (LOC_GRID, LOC_GRID), interpolation=cv2.INTER_AREA)

    def reference_image(self, index):
        return decode_jpeg(self.ref_jpeg[index])

    # ------------------------------------------------------------------ inférence
    def inspect(self, image):
        """Analyse complète d'une photo ; renvoie toutes les étapes pour l'interface."""
        # Début de l’analyse d’une nouvelle photo : prétraitement, puis extraction des deux vecteurs.
        prep = prepare(image)
        view = zone_features(prep["rgb"], prep["gray"])[None]
        x = dense_sift(prep["gray"])[None]
        # On choisit l’expert correspondant à la vue de la photo.
        cluster = int(self.model.assign(view)[0])
        # Le score global (sans alignement) sert à la décision d’anomalie.
        score = float(self.model.score(view, x)[0])
        # La localisation utilise jusqu’à trois références saines proches et alignées, séparément du score global.
        refs = self._neighbours(x[0], cluster)
        dmap, details = self._distance_map(prep["gray"], refs)
        # Les écarts locaux sont exprimés en écarts-types par rapport aux cartes saines.
        z = (self._cells(dmap) - self.map_mu[cluster]) / self.map_sd[cluster]
        search = search_mask(prep["crop"])
        z = np.where(search, z, 0.0)
        # On sélectionne la cellule avec l’écart maximal, puis les trois cellules prioritaires.
        top = np.unravel_index(int(np.argmax(np.where(search, z, -np.inf))), z.shape)
        order = np.argsort(np.where(search, z, -np.inf).ravel())[::-1][:3]
        best = details[0]
        # Le résultat contient la décision (score > seuil), les images intermédiaires et la carte des écarts.
        return {**prep, "viewpoint": cluster, "score": score, "threshold": self.threshold,
                "anomaly": score > self.threshold, "zmap": z, "search": search,
                "top_cell": (int(top[0]), int(top[1])),
                "top3": [divmod(int(c), LOC_GRID) for c in order],
                "references": details, "reference": self.reference_image(best["index"]),
                "aligned": warp(prep["crop"], best["M"]), "alignment": best["method"],
                "inliers": best["inliers"]}


# =============================================================================== affichage
def heat_overlay(rgb, zmap, alpha=0.45, vmax=4.0):
    """Carte d'anomalie (écarts-types au-dessus du sain) superposée au jouet recadré."""
    # La carte 8 × 8 est agrandie et colorée pour aider le bénévole à savoir où regarder.
    full = cv2.resize(np.clip(zmap / vmax, 0, 1).astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    colour = cv2.applyColorMap((np.clip(full, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    colour = cv2.cvtColor(colour, cv2.COLOR_BGR2RGB)
    weight = (alpha * np.clip(full * 1.5, 0, 1))[..., None]
    return (rgb * (1 - weight) + colour * weight).astype(np.uint8)


def draw_cell(rgb, cell, colour=(255, 69, 58), width=2):
    out = rgb.copy()
    i, j = cell
    # Ce rectangle montre une cellule suspecte, pas une segmentation exacte du défaut.
    cv2.rectangle(out, (j * CELL, i * CELL), ((j + 1) * CELL - 1, (i + 1) * CELL - 1), colour, width)
    return out


def draw_keypoints(gray, kind, colour):
    kp, _ = keypoints(gray, kind)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return cv2.drawKeypoints(rgb, kp, None, color=colour,
                             flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS), len(kp)


def draw_grid(rgb, grid, colour=(255, 255, 255)):
    out = rgb.copy()
    step = SIZE / grid
    for i in range(1, grid):
        p = int(round(i * step))
        cv2.line(out, (p, 0), (p, SIZE - 1), colour, 1)
        cv2.line(out, (0, p), (SIZE - 1, p), colour, 1)
    return out
