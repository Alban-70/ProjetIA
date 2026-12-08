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


load_dotenv()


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


st.set_page_config(page_title="Détecteur d'offres frauduleuses", layout="wide")
st.title("Détecteur d'offres frauduleuses")
st.caption(
    "Comparaison du modèle texte et du modèle hybride alimenté par Gemini"
)

title = st.text_input("Titre")
company_profile = st.text_area("Description de l'entreprise", height=100)
description = st.text_area("Description du poste", height=180)
requirements = st.text_area("Exigences", height=130)
benefits = st.text_area("Avantages", height=100)

if st.button("Analyser l'offre", type="primary"):
    if not any([title, company_profile, description, requirements, benefits]):
        st.warning("Saisissez au moins une partie de l'offre.")
    else:
        offre_emploi = formater_offre(
            title,
            company_profile,
            description,
            requirements,
            benefits,
        )

        model = charger_modele()
        texte_modele = formater_texte_modele(
            title,
            company_profile,
            description,
            requirements,
            benefits,
        )
        prediction_texte = int(model.predict([texte_modele])[0])

        col_texte, col_gemini, col_hybride = st.columns(3)

        with col_texte:
            st.subheader("Modèle texte")
            if prediction_texte == 1:
                st.error("Offre prédite frauduleuse")
            else:
                st.success("Offre prédite légitime")

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba([texte_modele])[0]
                st.metric(
                    "Probabilité estimée de fraude",
                    f"{probabilities[1]:.1%}",
                )

        with col_gemini:
            st.subheader("Extraction Gemini")
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                st.error("Configurez GEMINI_API_KEY dans le fichier .env.")
            else:
                with st.spinner("Analyse structurée en cours..."):
                    try:
                        resultat = analyser_offre(api_key, offre_emploi)
                        st.json(resultat.model_dump())
                    except (GeminiNextGenAPIClientError, ValueError) as error:
                        st.error(f"Extraction Gemini impossible : {error}")
                        resultat = None

        with col_hybride:
            st.subheader("Modèle hybride")
            if not api_key:
                st.info("La prédiction hybride nécessite la clé GEMINI_API_KEY.")
            elif resultat is None:
                st.info(
                    "Prédiction hybride indisponible : l'extraction Gemini "
                    "n'a pas abouti. La prédiction texte reste affichée."
                )
            else:
                try:
                    modele_hybride = charger_modele_structure()
                except FileNotFoundError:
                    st.info(
                        "Le modèle hybride n'est pas encore entraîné. "
                        "Générez model_structured_experiment.pkl avec le "
                        "pipeline d'entraînement."
                    )
                else:
                    features_hybrides = preparer_features_hybrides(
                        [texte_modele],
                        pd.DataFrame([resultat.model_dump()]),
                    )
                    prediction_hybride = int(
                        predire_avec_seuil(
                            modele_hybride,
                            features_hybrides,
                        )[0]
                    )
                    st.caption(
                        "Prédiction combinant le texte intégral et les "
                        "caractéristiques structurées extraites par Gemini. "
                        "Seuil réglé pour un rappel minimal de "
                        f"{RAPPEL_MINIMAL_CIBLE:.0%} en validation."
                    )
                    if prediction_hybride == 1:
                        st.error("Offre signalée comme potentiellement frauduleuse")
                    else:
                        st.success("Offre prédite légitime")
