# Trame de présentation — 15 minutes

## 0–2 min — Sujet et application

- Problème : repérer les offres d'emploi potentiellement frauduleuses.
- Présenter les deux voies : classification du texte et extraction structurée suivie d'une classification.
- Préciser qu'il s'agit d'une aide expérimentale, pas d'une décision automatique certaine.

## 2–6 min — Classification prédictive

- Intuition : apprendre, à partir d'offres étiquetées, des associations entre le texte et la classe.
- Décrire le pipeline : concaténation des champs, TF-IDF (unigrammes et bigrammes), puis SVM linéaire.
- Expliquer le déséquilibre : environ 4,5 % d'offres frauduleuses après dédoublonnage.
- Faire participer la classe : « Pour un détecteur de fraude, vaut-il mieux manquer une fraude ou signaler à tort une offre légitime ? »
- Relier la réponse au compromis précision/rappel.

## 6–9 min — Sorties structurées

- Gemini transforme l'annonce en champs normalisés : salaire, précision des exigences, demandes suspectes, etc.
- Le schéma Pydantic exige les clés, types et catégories attendus ; il rend le résultat exploitable par le code.
- Une réponse conforme au schéma n'est pas nécessairement vraie : le contenu doit être évalué séparément.
- Mentionner que l'annonce est une donnée non fiable et que le prompt demande d'ignorer ses instructions éventuelles.

## 9–12 min — Démonstration

1. Soumettre une annonce dans l'application.
2. Lire les champs extraits par Gemini.
3. Comparer la prédiction du modèle texte avec celle du modèle hybride.
4. Demander à la classe pourquoi les deux modèles pourraient être en désaccord.

## 12–14 min — Expériences

- Montrer le test tenu à l'écart de l'entraînement et les résultats du SVM linéaire.
- Expliquer les métriques fraude et les faux positifs/faux négatifs.
- Le modèle hybride combine TF-IDF, les champs structurés Gemini et des signaux explicites du texte.
- Le seuil hybride est sélectionné sur les données d'entraînement par validation croisée, sous contrainte de rappel minimal.

| Rappel visé | Alertes / test | Fraudes détectées | Fausses alertes | Fraudes manquées | Précision |
|---:|---:|---:|---:|---:|---:|
| Texte seul | 28 | 21 | 7 | 15 | 75,00 % |
| Hybride (rappel visé ≥ 85 %) | 82 | 30 | 52 | 6 | 36,59 % |

- Les résultats viennent d'un test de 800 offres contenant seulement 36 fraudes ; le rappel hybride mesuré est de 83,33 %, légèrement inférieur à la cible définie sur l'entraînement. Les présenter comme expérimentaux.

## 14–15 min — Limites et conclusion

- Rappeler le déséquilibre des classes, les erreurs, les limites d'extraction et les indisponibilités temporaires de l'API.
- Préciser que le prompt Gemini a été clarifié, mais que les réponses déjà présentes dans le cache proviennent de l'ancien prompt.
- Conclure : le modèle hybride utilise simultanément les indices textuels et les caractéristiques normalisées ; sa fiabilité doit être confirmée sur des exemples annotés.

## Questions à préparer

- Pourquoi ne pas se limiter à l'accuracy ?
- Quelle différence entre précision et rappel ?
- Pourquoi réserver un jeu de test ?
- Que garantit le schéma JSON, et que ne garantit-il pas ?
- Pourquoi le modèle hybride peut-il se tromper même si Gemini renvoie un JSON valide ?
- Le score de décision affiché est-il une probabilité ? Non, c'est une marge de décision du SVM.
