import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "salary_announced",
    "salary_min",
    "salary_max",
    "company_description",
    "requirements_specific",
    "payment_requested",
    "personal_info_requested",
    "suspicious_tone",
    "suspicious_phrase_count",
    "word_count",
    "url_count",
    "email_count",
    "exclamation_count",
]
BOOLEAN_FEATURES = [
    "salary_announced",
    "company_description",
    "requirements_specific",
    "payment_requested",
    "personal_info_requested",
    "suspicious_tone",
]
RAPPEL_MINIMAL_CIBLE = 0.85


def preparer_features_hybrides(
    textes: pd.Series | list[str],
    features: pd.DataFrame,
) -> pd.DataFrame:
    if len(textes) != len(features):
        raise ValueError(
            "Le nombre de textes doit correspondre au nombre d'extractions Gemini."
        )
    if "suspicious_phrases" not in features:
        raise ValueError("Le champ 'suspicious_phrases' est absent des extractions.")

    result = features.copy()
    texte_series = pd.Series(textes, index=result.index, dtype="string").fillna("")
    result["texte"] = texte_series
    result["suspicious_phrase_count"] = result.pop(
        "suspicious_phrases"
    ).map(len)
    for column in BOOLEAN_FEATURES:
        result[column] = result[column].astype(int)

    result["word_count"] = texte_series.str.findall(r"\b\w+\b").str.len()
    result["url_count"] = texte_series.str.findall(
        r"(?i)\b(?:https?://|www\.)\S+"
    ).str.len()
    result["email_count"] = texte_series.str.findall(
        r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b"
    ).str.len()
    result["exclamation_count"] = texte_series.str.count("!")
    return result


def construire_modele_hybride() -> Pipeline:
    pretraitement = ColumnTransformer([
        (
            "texte",
            TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                max_features=10000,
            ),
            "texte",
        ),
        (
            "numerique",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            NUMERIC_FEATURES,
        ),
        (
            "categoriel",
            OneHotEncoder(handle_unknown="ignore"),
            ["requirements_level"],
        ),
    ])
    return Pipeline([
        ("pretraitement", pretraitement),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            ),
        ),
    ])


def entrainer_modele_hybride(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    rappel_minimal: float = RAPPEL_MINIMAL_CIBLE,
) -> tuple[Pipeline, float, dict[str, dict[str, float]], float, float, float]:
    poids = [0.05, 0.1, 0.25, 0.5, 1.0]
    validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    recherche = GridSearchCV(
        construire_modele_hybride(),
        param_grid={
            "pretraitement__transformer_weights": [
                {"texte": 1.0, "numerique": weight, "categoriel": weight}
                for weight in poids
            ],
        },
        scoring="f1",
        cv=validation,
        n_jobs=1,
    )
    recherche.fit(X_train, y_train)
    scores_hors_fold = cross_val_predict(
        recherche.best_estimator_,
        X_train,
        y_train,
        cv=validation,
        method="decision_function",
        n_jobs=1,
    )
    precisions, rappels, seuils = precision_recall_curve(
        y_train,
        scores_hors_fold,
    )
    seuils_admissibles = [
        index
        for index, rappel in enumerate(rappels[:-1])
        if rappel >= rappel_minimal
    ]
    if not seuils_admissibles:
        raise ValueError(
            f"Aucun seuil ne permet d'atteindre le rappel minimal "
            f"de {rappel_minimal:.0%}."
        )

    meilleur_index = max(
        seuils_admissibles,
        key=lambda index: (precisions[index], seuils[index]),
    )
    seuil_retenu = float(seuils[meilleur_index])
    precision_validation = float(precisions[meilleur_index])
    rappel_validation = float(rappels[meilleur_index])
    modele = recherche.best_estimator_
    modele.decision_threshold_ = seuil_retenu

    return (
        modele,
        recherche.best_score_,
        recherche.best_params_["pretraitement__transformer_weights"],
        seuil_retenu,
        precision_validation,
        rappel_validation,
    )


def predire_avec_seuil(modele: Pipeline, X: pd.DataFrame) -> np.ndarray:
    seuil = getattr(modele, "decision_threshold_", None)
    if seuil is None:
        raise ValueError(
            "Le modèle ne contient pas de seuil de décision calibré. "
            "Réentraînez-le avec train_hybrid.py."
        )
    return (modele.decision_function(X) >= seuil).astype(int)
