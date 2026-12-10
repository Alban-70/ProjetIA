import os

import joblib
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai._interactions_errors import GeminiNextGenAPIClientError
from gemini_extraction import INSTRUCTIONS_EXTRACTION, OffreExtraite
from hybrid_pipeline import (
    RAPPEL_MINIMAL_CIBLE,
    predire_avec_seuil,
    preparer_features_hybrides,
)


st.set_page_config(
    page_title="Détecteur d'offres frauduleuses",
    page_icon="🔎",
    layout="wide",
)

load_dotenv()


def appliquer_style():
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(ellipse at top left, #eaf3ff 0, transparent 38%),
                linear-gradient(145deg, #f8fafc 0%, #f1f5f9 100%);
        }
        .block-container {
            max-width: 1320px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3 {
            color: #172b4d;
            letter-spacing: -0.025em;
        }
        [data-testid="stCaptionContainer"] {
            color: #64748b;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(255, 255, 255, 0.88);
            border-color: #e2e8f0;
            border-radius: 16px;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.045);
        }
        .stButton > button,
        .stFormSubmitButton > button {
            min-height: 2.8rem;
            border-radius: 10px;
            font-weight: 650;
        }
        .stTextInput input,
        .stTextArea textarea {
            border-radius: 10px;
            border-color: #d7e0eb;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def charger_modele():
    return joblib.load("model.pkl")


@st.cache_resource
def charger_modele_structure():
    return joblib.load("model_structured_experiment.pkl")


def formater_offre(title, company_profile, description, requirements, benefits):
    return (
        f"Titre :\n{title}\n\n"
        f"Entreprise :\n{company_profile}\n\n"
        f"Description :\n{description}\n\n"
        f"Exigences :\n{requirements}\n\n"
        f"Avantages :\n{benefits}"
    )


def formater_texte_modele(title, company_profile, description, requirements, benefits):
    return "\n".join(
        [title, company_profile, description, requirements, benefits]
    )


def analyser_offre(api_key, offre_emploi):
    prompt = f"""
{INSTRUCTIONS_EXTRACTION}

Analyze this job advertisement:
{offre_emploi}
"""

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=30_000,
            retry_options=types.HttpRetryOptions(attempts=4),
        ),
    )
    response = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": OffreExtraite.model_json_schema(),
        },
    )

    return OffreExtraite.model_validate_json(response.output_text)


def afficher_resultat_texte(model, texte_modele):
    with st.container(border=True):
        st.subheader("1 · Analyse du texte")
        prediction = int(model.predict([texte_modele])[0])
        if prediction == 1:
            st.warning("À vérifier — signaux de fraude détectés")
        else:
            st.success("Aucun signal de fraude détecté")

        if hasattr(model, "predict_proba"):
                    probability = model.predict_proba([texte_modele])[0][1]
                    st.metric("Score estimé de fraude", f"{probability:.1%}")
        st.caption("Classe directement le contenu textuel de l'offre.")


def afficher_resultat_gemini(api_key, offre_emploi):
    with st.container(border=True):
        st.subheader("2 · Extraction structurée")
        if not api_key:
            st.info("Configurez GEMINI_API_KEY pour activer l'analyse Gemini.")
            return None

        with st.spinner("Gemini analyse l'offre…"):
            try:
                resultat = analyser_offre(api_key, offre_emploi)
            except (GeminiNextGenAPIClientError, ValueError) as error:
                st.error(f"Extraction impossible : {error}")
                return None

        st.caption("Champs extraits et validés selon le schéma strict.")
        st.json(resultat.model_dump())
        return resultat


def afficher_resultat_hybride(api_key, resultat, texte_modele):
    with st.container(border=True):
        st.subheader("3 · Analyse combinée")
        if not api_key:
            st.info("L'analyse combinée nécessite la clé API Gemini.")
            return
        if resultat is None:
            st.info("Indisponible pour cette analyse ; le résultat texte reste affiché.")
            return

        try:
            model = charger_modele_structure()
        except FileNotFoundError:
            st.info(
                "Modèle hybride absent. Entraînez-le avec `train_hybrid.py`."
            )
            return

        features = preparer_features_hybrides(
            [texte_modele],
            pd.DataFrame([resultat.model_dump()]),
        )
        prediction = int(predire_avec_seuil(model, features)[0])
        classifier = model.named_steps["classifier"]
        fraud_index = list(classifier.classes_).index(1)
        fraud_score = model.predict_proba(features)[0][fraud_index]
        if prediction == 1:
            st.warning("À vérifier — signaux de fraude détectés")
        else:
            st.success("Aucun signal de fraude détecté")
        st.metric("Score estimé de fraude", f"{fraud_score:.1%}")
        st.caption(
            "Combine texte et extraction Gemini. Seuil choisi pour un rappel "
            f"minimal de {RAPPEL_MINIMAL_CIBLE:.0%} en validation. "
            "Le pourcentage est indicatif et non calibré."
        )


appliquer_style()
st.title("Détecteur d’offres frauduleuses")
st.markdown(
    "Comparez une analyse du texte à une analyse enrichie par Gemini. "
    "Les résultats sont des **indicateurs à vérifier**, pas une décision certaine."
)

with st.form("offer_analysis"):
    col_details, col_description = st.columns(2, gap="large")
    with col_details:
        st.subheader("Informations du poste")
        title = st.text_input("Titre du poste")
        company_profile = st.text_area(
            "Présentation de l’entreprise",
            height=110,
            placeholder="Activité, taille ou informations sur l’employeur…",
        )
        requirements = st.text_area(
            "Exigences",
            height=115,
            placeholder="Compétences, expérience et qualifications…",
        )
    with col_description:
        st.subheader("Contenu de l’offre")
        description = st.text_area(
            "Description du poste",
            height=190,
            placeholder="Missions et responsabilités…",
        )
        benefits = st.text_area(
            "Salaire et avantages",
            height=115,
            placeholder="Rémunération, avantages et conditions…",
        )
    submitted = st.form_submit_button(
        "Analyser l’offre",
        type="primary",
        use_container_width=True,
    )

if submitted:
    if not any(
        value.strip()
        for value in [title, company_profile, description, requirements, benefits]
    ):
        st.warning("Saisissez au moins une partie de l’offre.")
    else:
        offre_emploi = formater_offre(
            title.strip(),
            company_profile.strip(),
            description.strip(),
            requirements.strip(),
            benefits.strip(),
        )
        texte_modele = formater_texte_modele(
            title.strip(),
            company_profile.strip(),
            description.strip(),
            requirements.strip(),
            benefits.strip(),
        )
        st.divider()
        st.subheader("Résultats de l’analyse")

        col_texte, col_gemini, col_hybride = st.columns(3, gap="medium")
        with col_texte:
            afficher_resultat_texte(charger_modele(), texte_modele)

        api_key = os.getenv("GEMINI_API_KEY")
        with col_gemini:
            resultat = afficher_resultat_gemini(api_key, offre_emploi)

        with col_hybride:
            afficher_resultat_hybride(api_key, resultat, texte_modele)

        st.caption(
            "Une alerte signale un cas à examiner, pas une fraude confirmée. "
            "Le score de probabilité du modèle texte n’est pas calibré."
        )
