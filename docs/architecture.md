# Architecture des recommandations

## Du profil au classement

```mermaid
flowchart LR
  F["Questionnaire Streamlit"] --> P["UserProfile"]
  P --> E["Extraction des objectifs et contraintes"]
  E --> X["Filtrage des activités"]
  E --> S["Scores par bloc"]
  X --> K["Classement des activités compatibles"]
  S --> K
  K --> U["Recommandations et détail du classement"]
```

1. `app.py` crée un `UserProfile` à partir du texte libre et du formulaire. Les valeurs saisies couvrent le niveau, l’endurance, la force, la mobilité, la motivation et les disponibilités.
2. `recommender/extraction.py` reconnaît des expressions françaises, leurs négations et le contexte qui les entoure. Par exemple, « renforcer mon dos » décrit un objectif et « j’ai mal au dos » signale une zone à ménager. `engine.resolve` fusionne ces signaux avec le questionnaire.
3. `engine.filter_hard` applique les contraintes explicites, dont le budget, l’eau, le contact et certaines charges articulaires. Les filtres rapides de lieu, de pratique en solo et de budget s’ajoutent à ces contraintes. Le plafond le plus bas s’applique au tarif de départ indiqué dans le catalogue. Le moteur conserve les motifs d’exclusion pour expliquer la décision.
4. `engine.recommend` calcule le score de chaque sport et classe les activités compatibles. Il présente jusqu’à cinq résultats. La page principale et l’assistant peuvent analyser un profil mis à jour lorsqu’aucune activité ne correspond.
5. La vue **Comparer deux sports** présente les coûts, le format, le lieu, l’intensité et les objectifs de deux recommandations. `ui/explain_ui.py` affiche les décisions, les scores et les exclusions.

## Catalogue

Le moteur charge la feuille `Disciplines` de [data/sports.xlsx](../data/sports.xlsx). Chaque ligne décrit un sport par sa description française, les objectifs travaillés, les qualités physiques sollicitées, le format, le lieu de pratique, les impacts, le contact, le matériel et le budget estimé. Les champs contenant plusieurs valeurs sont séparés par une barre verticale dans le classeur.

Les fiches contiennent aussi des charges articulaires de 0 à 3. Ces annotations pédagogiques servent à comparer des activités. Pour un avis adapté à la santé d’une personne, il faut consulter un professionnel.

## Calcul du score

| Bloc | Poids par défaut | Ce qui est comparé |
| --- | ---: | --- |
| Objectifs | 35 % | Objectifs et zones travaillées |
| Condition physique | 30 % | Capacités, niveau, fréquence et intensité visée |
| Préférences | 20 % | Format, environnement et familles d’activités |
| Contraintes | 15 % | Impacts, contact, budget et zones à ménager |

Quand les deux composantes sont disponibles, la note d’un bloc vaut `0,40 × score structuré + 0,60 × score textuel`. Le score structuré repose sur les fiches et le profil résolu. Le score textuel vient de la [comparaison des textes](modeles-nlp.md). Lorsqu’une seule composante est disponible, elle fournit toute la note du bloc.

Le moteur calcule une moyenne pondérée sur les blocs disponibles, puis applique les pénalités prévues pour limiter la place d’une activité qui se rapproche trop d’une limite. Le score affiché est relatif au catalogue et sert au classement.

## Administration

- **Suivi** présente le volume, la latence et les sports souvent proposés. Les outils avancés donnent accès au catalogue, à la projection des sports et au réglage des poids.
- **Historique et logs** permet de filtrer les analyses par date et par modèle, de consulter les exclusions et de rejouer une recommandation à partir du texte, des valeurs du formulaire et des poids enregistrés. Les journaux techniques se filtrent par niveau et par texte.
- **Tests et modèles** vérifie des scénarios dans le moteur choisi et affiche les rapports de comparaison.

Les recommandations sont enregistrées dans `data/logs/runs.jsonl`, les journaux techniques dans `data/logs/app.log` et les comparaisons dans `data/logs/benchmark.jsonl`. L’historique contient le texte du questionnaire. La variable d’environnement `ADMIN_PASSWORD` permet d’activer le contrôle d’accès à la page Admin.
