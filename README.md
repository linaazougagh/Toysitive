# TOYSITIVE — Une seconde vie pour chaque jouet

**Sujet 16 : Visual Anomaly Detection (Image)** · Lina · Asmae · Adam

TOYSITIVE signale automatiquement les jouets d'occasion qui présentent une anomalie visible, pour aider les bénévoles d'associations à trier les dons avant de les redistribuer. Le modèle apprend uniquement à quoi ressemble un jouet sain : il n'a jamais vu de défaut. Il signale tout écart majeur et montre où regarder ; la décision finale appartient au bénévole.

| AUROC | Défauts détectés | Fausses alertes | Zone n° 1 sur le vrai défaut |
|---|---|---|---|
| **0,74** (IC 95 % : 0,58–0,88) · version 3 : 0,57 | **28/60** (47 %) | **4/15** jouets sains (leave-one-out) | **57 %** (hasard : 21 %) |

Évaluation sur 75 photos jamais vues (15 saines, 60 avec un défaut). Détails : [FICHE_TECHNIQUE_TOYSITIVE.pdf](FICHE_TECHNIQUE_TOYSITIVE.pdf).

![Les 4 phases sur une photo de test](reports/sujet16/pipeline_exemple.png)

## Les 4 phases du sujet

| Phase | Méthode | Code ([src/toysitive_vision.py](src/toysitive_vision.py)) |
|---|---|---|
| 1. Prétraitement | Recadrage du jouet, 160 × 160 px, filtre médian 3 × 3 ; alignement ORB + RANSAC vers la photo saine la plus proche (repli ECC) | `crop_toy`, `denoise`, `align` |
| 2. Caractéristiques | Histogrammes par zones (4 × 4) ; SIFT dense (RootSIFT, grille 8 × 8) retenu ; ORB et SIFT en sac de mots visuels comparés | `zone_features`, `dense_sift`, `BagOfVisualWords` |
| 3. Apprentissage | 6 points de vue (KMeans) × One-Class SVM (RBF, ν = 0,05) entraînés sur 258 photos saines ; Isolation Forest comparé | `ViewpointExperts` |
| 4. Reconnaissance | Score = écart au sain de son point de vue ; alerte au-dessus du seuil (5,90) ; carte des zones suspectes ; recommandation vert / orange / rouge | `AnomalyEngine.inspect` |

Aucune photo avec défaut ne sert à apprendre ni à fixer le seuil.

## Démonstration

- **Interface de soutenance** : télécharger [soutenance/TOYSITIVE_soutenance.html](soutenance/TOYSITIVE_soutenance.html) puis l'ouvrir dans Chrome ou Edge (fichier unique, sans installation ni internet). Onglets : Accueil, Inspection (Toy Doctor + 4 phases), Défi jury contre IA, Seuil, Méthode, Résultats, Limites.
- **Application Streamlit** : Sujet 16 · Pipeline, Toy Doctor, Rescue Journey, Donation Passport, AI Lab.
- **Photos de test** : [soutenance/photos_demo/](soutenance/photos_demo/), jamais vues à l'entraînement.

## Lancer le projet

```bash
pip install -r requirements.txt
python -m streamlit run app/toysitive_v4.py          # le modèle entraîné est fourni dans models/

# Pour tout recalculer :
python src/train_sujet16.py        # entraînement + évaluation + figures (~5 min)
python src/verif_protocole.py      # vérifications scientifiques (~1 min)
python src/export_soutenance.py    # reconstruit la page de soutenance
```

## Organisation

| Dossier | Contenu |
|---|---|
| `src/` | Moteur (4 phases), entraînement, vérifications, export ; scripts des versions précédentes |
| `app/` | Application Streamlit (`toysitive_v4.py` = version finale) |
| `models/` | Modèles entraînés |
| `reports/sujet16/` | Résultats chiffrés (`summary.json`, `verification.json`, CSV) et figures |
| `soutenance/` | Interface interactive, logo, photos de démonstration |
| `data/raw/` | Jeu LEAN TRONIC (format COCO) |

## Limites

Peu de photos saines en évaluation (15, dont 4 en test), donc des intervalles de confiance larges ; un seul modèle de jouet ; environ la moitié des défauts détectés au seuil choisi. Outil d'aide : il ne remplace pas une inspection humaine.

---

Données : *LEAN TRONIC Quality Control* (Roboflow Universe, licence CC BY 4.0). Prototype académique — aucune certification de sécurité.
