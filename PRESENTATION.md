# Trame de présentation — 15 minutes

## 0–2 min — Sujet et application

- Problème : repérer les offres d'emploi potentiellement frauduleuses.
- Présenter les deux voies : classification du texte et extraction structurée suivie d'une classification.
- Préciser qu'il s'agit d'une aide expérimentale, pas d'une décision automatique certaine.

## 2–6 min — Classification prédictive

- Intuition : apprendre, à partir d'offres étiquetées, des associations entre le texte et la classe.
- Décrire le pipeline : concaténation des champs, TF-IDF (unigrammes et bigrammes), puis régression logistique.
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

- Montrer le test tenu à l'écart de l'entraînement et la comparaison régression logistique/SVM.
- Expliquer les métriques fraude et les faux positifs/faux négatifs.
- Ne pas présenter les résultats hybrides provisoires comme définitifs : le modèle testé a été entraîné sur 2 149 extractions, avec seulement 18 fraudes dans son jeu de test. Le cache est depuis monté à 2 224 extractions, mais le modèle n'a pas été réentraîné sur ces nouvelles lignes.

## 14–15 min — Limites et conclusion

- Rappeler le déséquilibre des classes, les erreurs, les limites d'extraction et les indisponibilités temporaires de l'API.
- Conclure : le modèle texte classe directement ; le modèle hybride dépend d'abord de la qualité des caractéristiques extraites.

## Questions à préparer

- Pourquoi ne pas se limiter à l'accuracy ?
- Quelle différence entre précision et rappel ?
- Pourquoi réserver un jeu de test ?
- Que garantit le schéma JSON, et que ne garantit-il pas ?
- Pourquoi le modèle hybride peut-il se tromper même si Gemini renvoie un JSON valide ?
- La probabilité affichée est-elle une confiance calibrée ? Non, pas encore.
