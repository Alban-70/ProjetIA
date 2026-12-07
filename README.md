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

Gemini renvoie un JSON validé par un schéma Pydantic strict : présence et fourchette de salaire, qualité de la description d'entreprise, précision des exigences, demandes de paiement ou d'informations personnelles, ton suspect et phrases suspectes.

Le classifieur hybride reçoit ces variables structurées — pas le texte brut — et prédit la classe. Les variables booléennes et numériques sont prétraitées ; le niveau des exigences est encodé en catégories. La liste des phrases suspectes est résumée par son nombre pour le classifieur.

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

L'expérience Gemini est **incomplète** : le cache contient actuellement 2 224 extractions sur les 4 000 prévues. Le modèle hybride provisoire a été entraîné sur les 2 149 extractions disponibles au dernier entraînement, puis évalué sur 430 offres, dont seulement 18 frauduleuses : accuracy 87 %, précision fraude 15 %, rappel fraude 44 %, F1 fraude 22 %. Cet échantillon positif est trop petit pour conclure ; ces scores ne constituent pas une comparaison finale avec le modèle texte.

La qualité des extractions Gemini n'a pas encore été mesurée sur un jeu de référence annoté manuellement.

## Limites

- Les classes sont fortement déséquilibrées ; l'accuracy seule est peu informative. Précision, rappel, F1 et matrice de confusion doivent être interprétés ensemble.
- Les performances du modèle hybride sont provisoires tant que les 4 000 extractions et la comparaison sur le même test ne sont pas terminées.
- Une sortie Gemini conforme au schéma peut contenir une extraction incorrecte. Une évaluation manuelle reste nécessaire.
- Gemini peut être lent ou retourner une erreur temporaire de surcharge (429/503). L'application réessaie un nombre limité de fois ; si le service reste indisponible, la prédiction texte reste affichée mais le résultat hybride n'est pas disponible.
- La probabilité affichée par la régression logistique n'a pas été calibrée ; elle ne doit pas être interprétée comme une confiance certifiée.
- Les offres sont en anglais tandis que les consignes d'extraction sont rédigées en français ; l'effet de cette différence linguistique reste à évaluer.
