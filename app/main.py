import sys
from pathlib import Path

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocess import preprocess, read_image
from features import extract_features
from localize import localize

st.set_page_config(
    page_title="TOYSITIVE",
    page_icon="🧸",
    layout="wide"
)

@st.cache_resource
def load_models():
    return joblib.load(
        ROOT / "models" / "anomaly_models.joblib"
    )


@st.cache_data
def load_dataset():
    return pd.read_csv(
        ROOT / "data" / "processed" /
        "features_manifest.csv"
    )


models = load_models()
df = load_dataset()

st.title("🧸 TOYSITIVE")
st.caption("Computer Vision for Social Impact")

page = st.sidebar.radio(
    "Navigation",
    ["Accueil", "Toy Doctor", "AI Lab"]
)

categories = {
    "Poupée en porcelaine": "porcelain_doll",
    "Jouet": "toy",
    "Brique de construction": "toy_brick"
}

if page == "Accueil":

    st.header("Une seconde vie pour chaque jouet")

    st.write(
        "TOYSITIVE accompagne les associations dans "
        "l'inspection visuelle des jouets destinés aux dons."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Images réelles", len(df))
    c2.metric("Catégories", 3)
    c3.metric("Modèles entraînés", 30)

    st.subheader("Comment fonctionne TOYSITIVE ?")

    st.write(
        "1. Acquisition ou importation d'une photo.\n\n"
        "2. Prétraitement et extraction des caractéristiques.\n\n"
        "3. Détection des anomalies potentielles.\n\n"
        "4. Vérification par un bénévole."
    )

    st.info(
        "Prototype académique : le contrôle humain "
        "reste indispensable avant tout don."
    )

elif page == "Toy Doctor":

    st.header("🔍 Toy Doctor")

    category_label = st.selectbox(
        "Catégorie du jouet",
        list(categories)
    )

    category = categories[category_label]

    camera = st.selectbox(
        "Angle de vue",
        [1, 2, 3, 4, 5]
    )

    algorithm = st.selectbox(
        "Algorithme",
        ["OneClassSVM", "IsolationForest"]
    )

    name = f"{category}_C{camera}"

    reference = cv2.imread(
        str(ROOT / "data" / "references" / f"{name}.png")
    )

    source = st.radio(
        "Source de l'image",
        ["Exemple Real-IAD", "Importer une photo"]
    )

    image = None
    selected_row = None

    if source == "Exemple Real-IAD":

        examples = df[
            (df["category"] == category) &
            (df["camera"] == camera) &
            (df["split"] == "test")
        ]

        demo_type = st.selectbox(
            "Exemples de démonstration",
            ["Tous", "Sains", "Avec anomalie"]
        )

        if demo_type == "Sains":
            examples = examples[examples["label"] == 0]
        elif demo_type == "Avec anomalie":
            examples = examples[examples["label"] == 1]

        index = st.selectbox(
            "Image",
            examples.index.tolist(),
            format_func=lambda i: Path(
                df.loc[i, "image_path"]
            ).name
        )

        selected_row = df.loc[index]
        image = read_image(selected_row)

    else:

        uploaded = st.file_uploader(
            "Importer une photo",
            type=["png", "jpg", "jpeg"]
        )

        st.caption(
            "Utilisez un jouet correspondant à la catégorie "
            "et à l'angle sélectionnés. Les photos libres "
            "ne sont pas encore validées expérimentalement."
        )

        if uploaded:

            image = cv2.imdecode(
                np.frombuffer(
                    uploaded.getvalue(), dtype=np.uint8
                ),
                cv2.IMREAD_COLOR
            )

            if image is not None:
                image = cv2.resize(image, (256, 256))
            else:
                st.error("Image illisible.")

    if image is not None:

        left, right = st.columns(2)

        left.image(
            image,
            channels="BGR",
            caption="Jouet à inspecter"
        )

        right.image(
            reference,
            channels="BGR",
            caption="Référence saine"
        )

        if st.button(
            "Lancer l'inspection",
            type="primary"
        ):

            with st.spinner("Analyse en cours..."):

                _, _, filtered, alignment = preprocess(
                    image, reference
                )

                vector = extract_features(
                    filtered
                ).reshape(1, -1)

                info = models[name]["algorithms"][algorithm]

                score = float(
                    -info["model"].score_samples(vector)[0]
                )

                threshold = info["threshold"]

                detected = score > threshold

                if detected:
                    st.warning(
                        "Anomalie potentielle détectée. "
                        "Vérification humaine recommandée."
                    )
                else:
                    st.info(
                        "Aucune anomalie détectée par le modèle. "
                        "Cela ne garantit pas l'absence de défaut."
                    )

                a, b, c = st.columns(3)

                a.metric("Score", f"{score:.4f}")
                b.metric("Seuil", f"{threshold:.4f}")
                c.metric("Prétraitement", alignment)

                st.caption(
                    "Le score est une mesure du modèle, "
                    "pas une probabilité de défaut."
                )

                heatmap, mask, overlay, top = localize(
                    image,
                    reference,
                    models[name]["localization"]
                )

                st.subheader("Carte des zones atypiques")

                st.image(
                    overlay,
                    channels="BGR",
                    caption="Carte thermique exploratoire"
                )

                st.warning(
                    "La localisation n'est pas suffisamment "
                    "fiable pour confirmer un défaut."
                )

                if selected_row is not None:

                    label = (
                        "Anomalie"
                        if selected_row["label"] == 1
                        else "Normal"
                    )

                    st.write(
                        "Annotation réelle du dataset :", label
                    )

elif page == "AI Lab":

    st.header("📊 Évaluation scientifique")

    summary = pd.read_csv(
        ROOT / "reports" / "evaluation_summary.csv"
    )

    st.dataframe(summary)

    st.image(
        str(ROOT / "reports" / "model_comparison.png"),
        caption="Comparaison des algorithmes"
    )

    st.image(
        str(ROOT / "reports" / "confusion_matrices.png"),
        caption="Matrices de confusion"
    )

    st.subheader("Évaluation de la localisation")

    localization = pd.read_csv(
        ROOT / "reports" / "localization_metrics.csv"
    )

    a, b, c = st.columns(3)

    a.metric("IoU moyenne", f'{localization["iou"].mean():.2%}')
    b.metric(
        "Pixel AUROC",
        f'{localization["pixel_auroc"].mean():.2%}'
    )
    c.metric(
        "Top patch hit",
        f'{localization["top_patch_hit"].mean():.2%}'
    )

    st.image(
        str(ROOT / "reports" / "toy_doctor.png")
    )

    st.error(
        "Les performances actuelles sont insuffisantes "
        "pour une inspection autonome."
    )
