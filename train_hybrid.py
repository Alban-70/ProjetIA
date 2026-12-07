import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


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
features["suspicious_phrase_count"] = features["suspicious_phrases"].map(len)
features = features.drop(columns=["suspicious_phrases"])

colonnes_numeriques = [
    "salary_announced",
    "salary_min",
    "salary_max",
    "company_description",
    "requirements_specific",
    "payment_requested",
    "personal_info_requested",
    "suspicious_tone",
    "suspicious_phrase_count",
]
colonnes_booleennes = [
    "salary_announced",
    "company_description",
    "requirements_specific",
    "payment_requested",
    "personal_info_requested",
    "suspicious_tone",
]
for colonne in colonnes_booleennes:
    features[colonne] = features[colonne].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    features,
    df["fraudulent"],
    test_size=0.2,
    stratify=df["fraudulent"],
    random_state=RANDOM_STATE,
)

pretraitement = ColumnTransformer([
    (
        "numerique",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]),
        colonnes_numeriques,
    ),
    (
        "categoriel",
        OneHotEncoder(handle_unknown="ignore"),
        ["requirements_level"],
    ),
])

modele = Pipeline([
    ("pretraitement", pretraitement),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=RANDOM_STATE,
    )),
])
modele.fit(X_train, y_train)
predictions = modele.predict(X_test)

joblib.dump(modele, MODEL_PATH)
print(f"Modèle enregistré : {MODEL_PATH}")
print(f"Offres extraites et appariées : {len(df)}")
print("Répartition des classes :", df["fraudulent"].value_counts().to_dict())
print("Rapport de classification sur le test provisoire :")
print(classification_report(
    y_test,
    predictions,
    target_names=["Offre légitime", "Offre frauduleuse"],
    zero_division=0,
))
print("Matrice de confusion :")
print(confusion_matrix(y_test, predictions, labels=[0, 1]))
