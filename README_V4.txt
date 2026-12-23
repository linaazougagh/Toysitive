TOYSITIVE V4 — Sujet 16 : Visual Anomaly Detection
====================================================

Les fichiers des versions précédentes restent intacts (app/toysitive_v3.py, src/train_lean.py, ...).

1. LANCER (PowerShell, depuis le dossier TOYSITIVE)
---------------------------------------------------
   $py = "$HOME\Desktop\BrailleGuard\.venv\Scripts\python.exe"

   # Entraînement + évaluation + figures (environ 5 minutes, une seule fois)
   & $py .\src\train_sujet16.py

   # Interface
   & $py -m streamlit run .\app\toysitive_v4.py --server.port 8504

   Prérequis : data/raw/LEAN TRONIC QUALITY CONTROL.v1i.coco.zip
   Le diagnostic supervisé complémentaire (Toy Doctor) utilise models/toydoctor_supervised.joblib (src/train_toydoctor.py).


2. OÙ EST CHAQUE PHASE DU SUJET 16 DANS LE CODE
-----------------------------------------------
   Fichier principal : src/toysitive_vision.py

   Phase 1  Prétraitement
            crop_toy()   recadrage automatique du jouet (plus grande région colorée)
            denoise()    filtre médian 3x3 + niveaux de gris
            align()      alignement spatial ORB + test du ratio + RANSAC (repli ECC)

   Phase 2  Extraction de caractéristiques
            zone_features()       histogrammes d'intensité / saturation / teinte / gradient par zones (4x4)
            dense_sift_cells()    descripteurs locaux SIFT sur une grille 8x8 (descripteur retenu)
            BagOfVisualWords      ORB et SIFT en sacs de mots visuels (comparaison)

   Phase 3  Apprentissage non supervisé (photos SAINES uniquement)
            make_detector()       One-Class SVM (RBF, nu = 0,05) ou Isolation Forest (scikit-learn)
            ViewpointExperts      un détecteur par point de vue (KMeans sur les photos saines)

   Phase 4  Reconnaissance / inférence
            healthy_threshold()       seuil = 80e percentile des scores de photos SAINES jamais vues
            leave_one_out_alarms()    fausses alertes estimées sans biais (chaque photo saine jugée sans elle)
            AnomalyEngine.inspect()   score d'anomalie, décision (score > seuil), carte des zones
                                      suspectes (comparaison aux 3 photos saines alignées les plus proches,
                                      recherche limitée au jouet : search_mask())

   Évaluation et figures : src/train_sujet16.py  ->  reports/sujet16/  et  models/sujet16_engine.joblib


3. PROTOCOLE (À DIRE À L'ORAL)
------------------------------
   - Apprentissage : 258 photos saines du split « train ». Aucune photo avec défaut, ni pour
     apprendre, ni pour fixer le seuil.
   - Évaluation : 75 photos jamais vues (splits « valid » + « test ») : 15 saines, 60 avec défaut.
   - Métriques : AUROC + intervalle de confiance bootstrap, rappel, taux de fausses alertes,
     matrice de confusion, détection par type de défaut, localisation (la zone n°1 tombe-t-elle sur
     le défaut annoté ?) comparée au hasard.
   - Seuil : 80e percentile des scores des 15 photos saines d'évaluation (aucun défaut utilisé),
     fausses alertes estimées en leave-one-out. 80 % plutôt que 95 % : pour des jouets d'enfants,
     une vérification en trop coûte moins cher qu'un défaut manqué.
   - Biais découvert : environ 60 % des photos saines d'entraînement sont pivotées par l'augmentation
     Roboflow, 0 % des photos d'évaluation. C'est pourquoi le seuil n'est pas calculé sur les photos
     d'entraînement, et pourquoi l'alignement ORB + RANSAC précède la carte des zones.


4. PARCOURS DE DÉMONSTRATION (5 MINUTES)
----------------------------------------
   1. Accueil : le problème (jouets donnés), les 4 phases, les chiffres clés.
   2. « Sujet 16 · Pipeline » : choisir « Roue manquante », puis parcourir les onglets ① à ④.
      Montrer ensuite une photo « Sain » : pas d'alerte.
   3. « AI Lab » : biais des données, comparaison des descripteurs, experts par point de vue,
      courbe ROC, localisation, limites.
   4. « Toy Doctor » : inspection complète + enregistrement dans le Donation Passport.
   5. « Rescue Journey » / « Donation Passport » : suivi du jouet jusqu'à sa seconde vie.


5. LIMITES À ASSUMER
--------------------
   - 15 photos saines en évaluation : intervalles de confiance larges, lire les tendances.
   - Un seul modèle de jouet, fond contrôlé. Pour un autre jouet : nouvelles photos saines, même méthode.
   - Carte en 8x8 : une région, pas le contour exact de la pièce.
   - Outil d'aide à l'inspection, pas une certification de sécurité : la décision reste humaine.


6. INTERFACE INTERACTIVE DE SOUTENANCE (SANS SERVEUR, SANS INTERNET)
--------------------------------------------------------------------
   Fichier : soutenance\TOYSITIVE_soutenance.html  → double-clic, s'ouvre dans Chrome ou Edge.
   Toutes les images et tous les chiffres viennent du vrai pipeline (75 photos d'évaluation).
   Régénérer après un nouvel entraînement (dans cet ordre) :
       & $py .\src\verif_protocole.py      # vérifications scientifiques → reports\sujet16\verification.json (≈ 1 min)
       & $py .\src\export_soutenance.py    # reconstruit la page
   (le gabarit modifiable est soutenance\template.html ; verif_protocole.py ne réentraîne PAS le modèle)

   Onglets :
     🏠 Accueil         : problématique sociale, objectif, « comment ça marche » en 4 étapes,
                           bouton « Inspecter un jouet ».
     ① Inspection       : deux vues (touche V pour basculer) :
                           - 🩺 Diagnostic (Toy Doctor) : Référence saine / Jouet inspecté / Zone suspecte,
                             bandeau « ⚠ Anomalie détectée — Vérification humaine recommandée »,
                             recommandation 🟢 / 🟠 / 🔴 et « La décision finale appartient au bénévole ».
                           - 🔬 Les 4 phases : comparateur glissant, points ORB/SIFT, points de vue,
                             balayage animé et carte des zones suspectes.
                           La vérité reste cachée jusqu'à la touche R.
     ② Défi IA          : 10 photos au hasard (5 saines, 5 défauts). Le jury répond (S / D),
                           puis l'IA (avec sa recommandation) et la vérité sont révélées.
     ③ Seuil            : glisser le seuil → matrice de confusion, ROC et défauts détectés en direct.
                           Zones 🟠 « à vérifier / réparer » et 🔴 « mettre de côté » visibles sur l'axe.
     ④ Méthode          : 4 phases, biais Roboflow, comparaison des descripteurs (OCSVM / IF),
                           curseur du nombre de points de vue.
     ⑤ Résultats        : chiffres clés, localisation vs hasard, ablation, répartition des
                           recommandations, et 4 cartes de justification :
                           pourquoi ce seuil · pourquoi 6 points de vue · pourquoi 0,74 et pas 0,77 ·
                           validation et test bien séparés.
     ⑥ Limites          : limites assumées, pistes, utilité sociale.
     Bouton loupe 🔍 (en haut à droite) : agrandit tout pour le projecteur (re-clic = taille normale).

   Clavier : 0 accueil · 1–6 onglets · V diagnostic ↔ 4 phases · ← → phases · ↑ ↓ photo suivante
             · Espace lecture auto · R vérité.  Dans le défi : S sain · D défaut · Entrée suivant.
   Adresse directe : ...TOYSITIVE_soutenance.html#accueil, #inspection, #defi, #seuil, #methode,
                     #resultats, #limites, #phase4.

   Recommandations (règle) :
     🟢 score ≤ seuil (5,9)               → Aucune anomalie visible détectée
     🟠 entre le seuil et 217             → Jouet à vérifier ou à réparer
     🔴 au-dessus de 217                  → Jouet à mettre de côté pour inspection approfondie
     217 = le score le plus haut observé sur un jouet sain de calibration. Aucun défaut n'a servi.

   Vérifications scientifiques (src\verif_protocole.py, chiffres à citer) :
     - Séparation : 0 doublon entre entraînement / validation / test (écart minimal 3,6 contre
       2,4 pour une vraie copie Roboflow).
     - Résultats séparés : validation AUROC 0,72 · test AUROC 0,81 (seulement 4 sains en test).
     - 6 points de vue : choix refait sur la validation seule → on retrouve k = 6 ;
       plateau entre 3 et 8 groupes (0,72 à 0,75) ; un seul modèle : 0,62.
     - 0,74 contre 0,77 (alignement avant extraction) : écart +0,03, IC 95 % [−0,06 ; +0,12]
       → non significatif ; on garde le modèle le plus simple.
     - Seuil fixé sur la validation seule puis appliqué au test : 10/21 défauts, 1/4 fausse alerte.

   Scénario conseillé (5 min) :
     1. 🏠 Accueil : le problème social et l'objectif → bouton « Inspecter un jouet ».
     2. ① Diagnostic sur « Roue manquante » : 3 images, bandeau, recommandation → R.
        Puis V (les 4 phases) → Espace, glisser sur le comparateur.
     3. ② Défi : faire jouer le jury sur 3 ou 4 photos. Message : l'IA n'a jamais vu un seul défaut.
     4. ③ Glisser le seuil vers la gauche : plus de défauts trouvés, mais plus de fausses alertes.
        Bouton « Seuil officiel » pour revenir.
     5. ④ Curseur « points de vue » de 1 à 6 : l'AUROC monte de 0,62 à 0,74.
     6. ⑤ Résultats (dont les 4 justifications), puis ⑥ Limites pour conclure.
