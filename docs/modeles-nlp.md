# Modèles NLP et évaluation

## Préparation

`recommender/engine.py` construit quatre textes pour chaque discipline à partir du catalogue, un pour chaque bloc du score. Du côté utilisateur, `extraction.route_sentences` associe chaque clause aux blocs pertinents. Le moteur ajoute les valeurs du questionnaire sous forme de phrases pour les comparer à des textes de même nature.

### TF-IDF

`recommender/preprocess.py` nettoie les espaces et les apostrophes, passe le texte en minuscules, découpe les mots, retire les mots fréquents et réduit les mots aux formes racinées avec le stemmer français de NLTK. Scikit-learn ajuste un vectoriseur TF-IDF par bloc sur les textes du catalogue, avec des termes d’un ou deux mots. Les mots caractéristiques d’une discipline prennent davantage de poids. Les profils passent ensuite dans ces vectoriseurs déjà ajustés.

### SBERT

Le moteur charge le modèle multilingue préentraîné `paraphrase-multilingual-MiniLM-L12-v2` de Sentence Transformers. Il encode les textes du catalogue et les textes du profil en vecteurs normalisés. Deux formulations proches peuvent avoir des vecteurs proches, même si leurs mots diffèrent.

Le projet utilise le modèle tel quel. `data/.cache/` conserve les vecteurs des sports. Au démarrage, le moteur réutilise une copie complète présente dans `data/.cache/huggingface/`. Si elle est absente, Sentence Transformers utilise son cache habituel et télécharge les fichiers manquants via Hugging Face.

Le questionnaire prépare SBERT en arrière-plan dès son ouverture. Si le modèle se prépare encore lors de l’envoi du profil, TF-IDF fournit un classement immédiatement accessible. **Affiner avec SBERT** permet de le recalculer à la demande. La session réutilise son dernier classement quand le profil, les filtres, les poids et le moteur sont identiques.

## Similarité et classement

1. Pour chaque bloc, le moteur calcule la similarité cosinus entre les vecteurs du profil et des sports.
2. Il ramène les similarités sur une échelle de 0 à 1 par normalisation min-max sur le catalogue.
3. Avec SBERT, la composante textuelle combine en général 70 % de SBERT et 30 % de TF-IDF. Si aucun terme ne correspond dans le bloc, la similarité SBERT fournit toute la composante textuelle. Si SBERT est indisponible, TF-IDF fournit la composante textuelle.
4. Le classement hybride combine cette composante avec les [règles et pondérations](architecture.md#calcul-du-score).

La vue **Détail du classement** montre aussi les classements par similarité textuelle sur les descriptions. Les contraintes strictes s’appliquent aux sports affichés dans chaque méthode.

## Profils d’exemple

[evaluation/personas.py](../evaluation/personas.py) définit 19 scénarios, dont sept proposés dans le questionnaire. Chaque exemple réutilise le profil complet que le banc d’essai évalue, avec ses curseurs et ses valeurs de disponibilité. Le bouton tire un autre exemple à chaque clic.

[evaluation/benchmark.py](../evaluation/benchmark.py) contrôle la taille du classement et les propriétés attendues. Par exemple, un profil qui ne sait pas nager doit obtenir des activités hors de l’eau et au moins une activité orientée endurance. Les sept profils d’exemple requièrent chacun cinq recommandations. Pour les autres scénarios, un classement partiel est accepté s’il contient toutes les activités compatibles et au moins un résultat.

## Comparer les moteurs

La page **Admin → Tests et modèles** permet de contrôler les scénarios sur un seul moteur ou de comparer les deux. La même comparaison est disponible en ligne de commande.

```bash
python -m evaluation.benchmark
```

| Mesure | Calcul |
| --- | --- |
| Scénarios | Nombre de profils dont le classement satisfait les critères définis |
| Précision@5 | Part des sports proposés dans les catégories attendues, moyenne sur 14 intentions de `evaluation/gold.py` |
| Robustesse | Accord des classements entre reformulations d’une même intention, mesuré avec l’indice de Jaccard |
| Latence | Durée de recommandation et de chargement sur la machine utilisée |

L’évaluation repose sur un petit jeu pédagogique. Les rapports locaux permettent de comparer les réglages et de repérer une régression après une modification.
