# Détecteur d'offres d'emploi frauduleuses

Application Streamlit qui compare deux approches de classification :

1. un modèle prédictif qui classe directement le texte de l'offre ;
2. une approche hybride où Gemini extrait des caractéristiques structurées, ensuite utilisées par un classifieur.

Gemini ne décide pas si l'offre est frauduleuse : cette décision revient au classifieur.

## Données

Le projet utilise le jeu **Real or Fake Job Posting** de Shivam B. (environ 18 000 offres en anglais), disponible sur [Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction). La licence indiquée pour ce jeu dans les consignes du projet est **CC0**.

Téléchargez le fichier CSV et placez-le ici :

```text
data/data.csv
```

Le CSV et le cache des extractions Gemini sont ignorés par Git. Vérifiez la fiche Kaggle et citez-la dans tout travail dérivé.

## Installation et lancement

Python 3.11 ou plus récent est recommandé.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Créez un fichier `.env` à la racine du dépôt :

```text
GEMINI_API_KEY=votre_cle_api
```

Ne publiez jamais ce fichier ni la clé. Le fichier `.env` est exclu de Git.

Lancez l'application :

```bash
venv/bin/streamlit run app.py
```

L'application affiche :

- la prédiction du modèle texte ;
- les champs structurés retournés par Gemini ;
- la prédiction du classifieur hybride à partir de ces champs.

Le modèle texte est chargé depuis `model.pkl`. Le modèle hybride est chargé depuis `model_structured_experiment.pkl`.

## Rôle des deux approches

### Classification directe du texte

Les champs titre, profil de l'entreprise, description, exigences et avantages sont concaténés. Un pipeline TF-IDF transforme le texte en unigrammes et bigrammes (jusqu'à 10 000 caractéristiques), puis une régression logistique à classes pondérées prédit `fraudulent`.

Un SVM linéaire a également été évalué comme comparatif. Le modèle utilisé par l'application comme référence est la régression logistique.

### Sorties structurées Gemini et classifieur hybride

Gemini renvoie un JSON validé par un schéma Pydantic strict : présence et fourchette de salaire, qualité de la description d'entreprise, précision des exigences, demandes de paiement ou d'informations personnelles, ton suspect et phrases suspectes. Le prompt est en anglais, comme les offres, définit les cas ambigus (par exemple rémunération vague, CV ou coordonnées ordinaires) et inclut deux exemples synthétiques. Les phrases suspectes doivent être des citations exactes.

Le classifieur hybride combine le texte complet (TF-IDF, unigrammes et bigrammes), les variables structurées extraites par Gemini et des signaux textuels explicites (nombre de mots, liens, adresses e-mail et points d'exclamation). Cette combinaison permet au modèle d'utiliser à la fois le vocabulaire de l'offre et les indices normalisés extraits. Les données numériques sont imputées et standardisées ; le niveau des exigences est encodé en catégorie.

## Entraînement et expériences

Le script `projet.py` entraîne le modèle texte et compare régression logistique et SVM sur un test stratifié, reproductible (graine 42). Il lance aussi l'expérience hybride sur un échantillon stratifié de 4 000 offres ; cette étape appelle Gemini et peut prendre du temps ou être temporairement interrompue par une erreur de service.

Les réponses Gemini sont conservées dans `data/gemini_features_cache.jsonl` afin de reprendre les extractions sans rappeler le modèle pour les offres déjà traitées. Après constitution du cache, `train_hybrid.py` entraîne et enregistre le classifieur hybride à partir des offres appariées.

### Résultats disponibles

Après dédoublonnage sur les cinq champs texte, le jeu contient 16 066 offres, dont 718 frauduleuses (environ 4,5 %). Le test du modèle texte comporte 3 214 offres, dont 144 frauduleuses.

| Modèle texte | Accuracy | Précision fraude | Rappel fraude | F1 fraude | Average precision |
|---|---:|---:|---:|---:|---:|
| Régression logistique | 96,45 % | 57,28 % | 81,94 % | 67,43 % | 0,800 |
| SVM linéaire | 97,64 % | 72,97 % | 75,00 % | 73,97 % | 0,818 |

La régression logistique manque moins de fraudes sur ce test (26 contre 36 pour le SVM), tandis que le SVM produit moins de fausses alertes (40 contre 88). Le choix dépend donc du compromis souhaité.

Le cache contient 4 000 extractions. Les réglages de seuil ci-dessous sont comparés sur le même test stratifié de 800 offres (36 frauduleuses). La validation croisée, exécutée uniquement sur la partie entraînement, choisit d'abord un poids de 0,05 pour les caractéristiques numériques et catégorielles Gemini, contre 1 pour le TF-IDF. Le seuil maximise ensuite la précision sur les prédictions hors-fold sous une contrainte de rappel minimal. Le score de décision n'est pas une probabilité.

| Modèle / rappel visé | Seuil | Alertes | Fraudes détectées | Fausses alertes | Fraudes manquées | Précision | Rappel | F1 fraude | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Texte seul (seuil par défaut) | — | 41 | 25 | 16 | 11 | 60,98 % | 69,44 % | 64,94 % | 96,63 % |
| Hybride (60 %) | 0,3704 | 28 | 22 | 6 | 14 | 78,57 % | 61,11 % | 68,75 % | 97,50 % |
| Hybride (85 %, réglage actuel) | -0,7538 | 83 | 31 | 52 | 5 | 37,35 % | 86,11 % | 52,10 % | 92,87 % |
| Hybride (90 %) | -1,0551 | 122 | 33 | 89 | 3 | 27,05 % | 91,67 % | 41,77 % | 88,50 % |

Le réglage actuel vise un rappel minimal de 85 % : il détecte 31 fraudes, au prix de 52 fausses alertes sur ce test. Les seuils de 60 % et 90 % illustrent le compromis : quand on relève le rappel, le nombre d'alertes augmente aussi. L'average precision du modèle hybride est de 0,719, légèrement inférieure à celle du modèle texte seul (0,732). Avec seulement 36 fraudes dans le test, ces mesures restent incertaines.

Le prompt amélioré s'applique aux nouveaux appels Gemini. Les 4 000 réponses du cache ont été obtenues avec le prompt antérieur : les nouvelles consignes ne corrigent pas rétroactivement ces annotations. Une ré-extraction ou une annotation manuelle serait nécessaire pour mesurer leur effet sur les données historiques.

## Limites

- Les classes sont fortement déséquilibrées ; l'accuracy seule est peu informative. Précision, rappel, F1 et matrice de confusion doivent être interprétés ensemble.
- Une sortie Gemini conforme au schéma peut contenir une extraction incorrecte. Une évaluation manuelle reste nécessaire.
- Gemini peut être lent ou retourner une erreur temporaire de surcharge (429/503). L'application fait un seul appel par analyse : si le service est indisponible, elle affiche l'erreur et conserve la prédiction texte, mais le résultat hybride n'est pas disponible.
- La probabilité affichée par la régression logistique n'a pas été calibrée ; elle ne doit pas être interprétée comme une confiance certifiée.
