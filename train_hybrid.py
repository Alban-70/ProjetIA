import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from hybrid_pipeline import (
    entrainer_modele_hybride,
    predire_avec_seuil,
    preparer_features_hybrides,
    RAPPEL_MINIMAL_CIBLE,
)


DATA_PATH = Path("data/data.csv")
CACHE_PATH = Path("data/gemini_features_cache.jsonl")
MODEL_PATH = Path("model_structured_experiment.pkl")
TEXT_COLUMNS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
]
RANDOM_STATE = 42


def formater_offre(offre):
    def valeur(colonne):
        contenu = offre.get(colonne, "")
        return "" if pd.isna(contenu) else str(contenu)

    return f"""
Titre :
{valeur("title")}

Entreprise :
{valeur("company_profile")}

Description :
{valeur("description")}

Exigences :
{valeur("requirements")}

Avantages :
{valeur("benefits")}
"""


if not DATA_PATH.exists():
    raise FileNotFoundError(f"Jeu de données introuvable : {DATA_PATH}")
if not CACHE_PATH.exists():
    raise FileNotFoundError(
        f"Cache Gemini introuvable : {CACHE_PATH}. "
        "Lancez d'abord l'extraction Gemini du projet."
    )

df = pd.read_csv(DATA_PATH).drop_duplicates(subset=TEXT_COLUMNS).copy()
df["texte"] = df[TEXT_COLUMNS].fillna("").agg("\n".join, axis=1)
cache = {}
with CACHE_PATH.open(encoding="utf-8") as cache_file:
    for line in cache_file:
        if not line.strip():
            continue
        record = json.loads(line)
        cache[record["sha256"]] = record["features"]

df["sha256"] = df.apply(
    lambda offre: hashlib.sha256(
        formater_offre(offre).encode("utf-8")
    ).hexdigest(),
    axis=1,
)
df = df[df["sha256"].isin(cache)].copy()

if df.empty:
    raise ValueError(
        "Aucune extraction du cache ne correspond aux offres du jeu de données."
    )

features = pd.DataFrame(
    [cache[empreinte] for empreinte in df["sha256"]],
    index=df.index,
)
features = preparer_features_hybrides(df["texte"], features)

X_train, X_test, y_train, y_test = train_test_split(
    features,
    df["fraudulent"],
    test_size=0.2,
    stratify=df["fraudulent"],
    random_state=RANDOM_STATE,
)

(
    modele,
    score_cv,
    poids_retenus,
    seuil_retenu,
    precision_validation,
    rappel_validation,
) = entrainer_modele_hybride(X_train, y_train)
predictions = predire_avec_seuil(modele, X_test)
scores = modele.decision_function(X_test)

modele_texte = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=10000,
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
    ),
])
texte_test = df.loc[X_test.index, "texte"]
modele_texte.fit(df.loc[X_train.index, "texte"], y_train)
predictions_texte = modele_texte.predict(texte_test)
scores_texte = modele_texte.decision_function(texte_test)

joblib.dump(modele, MODEL_PATH)
print(f"Modèle enregistré : {MODEL_PATH}")
print(f"Offres extraites et appariées : {len(df)}")
print("Répartition des classes :", df["fraudulent"].value_counts().to_dict())
print(f"Meilleur F1 en validation croisée (entraînement) : {score_cv:.4f}")
print(f"Poids texte/Gemini retenus : {poids_retenus}")
print(
    f"Seuil retenu pour un rappel OOF >= {RAPPEL_MINIMAL_CIBLE:.0%} : "
    f"{seuil_retenu:.4f}"
)
print(
    f"Précision/rappel OOF au seuil retenu : "
    f"{precision_validation:.4f}/{rappel_validation:.4f}"
)
for nom, prediction, score in [
    ("Modèle texte seul", predictions_texte, scores_texte),
    ("Modèle hybride (texte + Gemini)", predictions, scores),
]:
    print(f"\n{nom}")
    print(f"Accuracy : {accuracy_score(y_test, prediction):.4f}")
    print(
        f"Précision fraude : "
        f"{precision_score(y_test, prediction, zero_division=0):.4f}"
    )
    print(f"Rappel fraude : {recall_score(y_test, prediction, zero_division=0):.4f}")
    print(f"F1 fraude : {f1_score(y_test, prediction, zero_division=0):.4f}")
    print(f"Average precision : {average_precision_score(y_test, score):.4f}")
