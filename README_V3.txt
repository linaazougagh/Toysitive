TOYSITIVE V3 — instructions Windows
==================================
Extraire ce ZIP dans le dossier TOYSITIVE existant. Les anciens fichiers restent intacts.
Prérequis: data/raw/LEAN TRONIC QUALITY CONTROL.v1i.coco.zip, src/train_lean.py et models/lean_models.joblib.
Le ZIP Toys Roboflow et les rapports Real-IAD sont exploités s'ils existent.
1. Entraîner le diagnostic auxiliaire:
   $py = "$HOME\Desktop\BrailleGuard\.venv\Scripts\python.exe"
   & $py .\src\train_toydoctor.py
2. Ouvrir la nouvelle interface:
   & $py -m streamlit run .\app\toysitive_v3.py --server.port 8503
3. Cliquer sur Démarrer une inspection.
Le modèle auxiliaire est supervisé (ExtraTrees classification et régression);
One-Class SVM et Isolation Forest restent les méthodes apprises uniquement sur du sain.
La localisation du rectangle est une prédiction, pas une annotation réelle.
La référence saine est choisie parmi les images d'entraînement.
Le modèle LEAN TRONIC est spécifique à une seule voiture de construction.
Pour les autres jouets, utiliser la comparaison de deux photos du même modèle.
Ne jamais présenter une alerte ou un passeport comme une certification de sécurité.
reports/toydoctor_example.png montre un exemple réel prédit lors du test de ce code.
