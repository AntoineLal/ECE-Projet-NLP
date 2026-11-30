# Recommandation d’activités sportives

Projet ECE ING5 *Data & IA* — **Analyse sémantique et systèmes intelligents de recommandation contextuelle**.

L’application propose jusqu’à cinq activités sportives à partir d’un profil rédigé librement en français. Elle compare les objectifs, le niveau, les préférences et les limites de la personne aux fiches de 146 sports, puis explique chaque recommandation.

📄 [Support de présentation (PDF)](docs/presentation.pdf) · ✏️ [Version modifiable (PowerPoint, vidéo intégrée)](docs/presentation.pptx) · 🎬 [Vidéo de démonstration](docs/demo/demo.mp4)

## Le sujet et notre choix

Le sujet demande de construire un système de recommandation qui **interprète un texte en langage naturel**, le compare à un **jeu de données de référence structuré**, calcule un **score d’affinité sémantique par blocs** et présente des recommandations **explicables** avec des visualisations. L’application de référence porte sur les compétences professionnelles ; le sujet autorise d’autres domaines.

Nous avons choisi l’**orientation sportive** :

- un profil sportif s’exprime naturellement en phrases (« je me fatigue vite en courant », « j’ai mal aux genoux », « je préfère être dehors ») ;
- les mêmes mots changent de sens selon le contexte : « renforcer mon dos » est un objectif, « j’ai mal au dos » est une limite ;
- les recommandations doivent respecter des contraintes concrètes (eau, contact, budget, articulations), ce qui oblige à combiner sémantique et règles.

## Le problème

Une personne qui veut reprendre le sport ne sait pas toujours quelle activité choisir parmi plus d’une centaine de disciplines. Une recherche par mots-clés échoue dès que la formulation diffère de la fiche (« me défouler » ≠ « effort intense »), et un simple score de similarité peut proposer un sport incompatible avec une blessure ou un budget.

## La solution proposée

Un moteur **hybride** qui associe trois sources d’information :

1. **Compréhension du texte** — `extraction.py` repère les objectifs, préférences, zones à ménager et négations (« je ne sais pas nager », « pas de sport de contact ») et route chaque phrase vers le bloc concerné.
2. **Similarité sémantique** — chaque bloc du profil est comparé aux fiches des sports avec **SBERT** (`paraphrase-multilingual-MiniLM-L12-v2`, 70 %) et **TF-IDF** (30 %), par similarité cosinus.
3. **Règles et données structurées** — les curseurs du questionnaire (échelles de Likert), les charges articulaires, le budget et le format de pratique filtrent les activités incompatibles et complètent le score.

Le score final est une **moyenne pondérée de quatre blocs** (Objectifs 35 %, Condition physique 30 %, Préférences 20 %, Contraintes 15 %), chaque bloc combinant `0,40 × score structuré + 0,60 × score textuel`.

```mermaid
flowchart LR
  Q["Questionnaire<br/>texte libre + Likert"] --> X["Extraction<br/>objectifs, limites, négations"]
  X --> F["Filtrage strict<br/>eau, contact, budget, articulations"]
  X --> S["Similarité par bloc<br/>SBERT 70 % + TF-IDF 30 %"]
  F --> K["Score pondéré<br/>4 blocs + pénalités"]
  S --> K
  K --> R["Top 5 expliqué<br/>graphiques, comparaison"]
  R -. optionnel .-> L["Gemini<br/>explications, chatbot"]
```

### Fonctionnalités

- **Questionnaire** mêlant texte libre, échelles de 1 à 5, niveau de pratique et disponibilités, avec des profils d’exemple.
- **Recommandations** classées avec score d’affinité, objectifs travaillés, lieu, coût et fiche détaillée.
- **Filtres rapides** (lieu, pratique en solo, budget) et vue **Comparer deux sports**.
- **Détail du classement** : scores par bloc, radar profil vs sport, carte des affinités, comparaison TF-IDF / SBERT / hybride, motifs d’exclusion.
- **Bonus IA (Gemini, facultatif)** : explication personnalisée vérifiée (chiffres et noms contrôlés) et assistant conversationnel qui modifie le profil puis relance le moteur. Sans clé, tout fonctionne avec des règles locales.
- **Pages annexes** : *Présentation* (pédagogie des modèles) et *Admin* (suivi, historique, journaux, benchmark).

### Le jeu de données

`data/sports.xlsx` (feuille `Disciplines`) contient **146 sports × 41 attributs**, construits et annotés par l’équipe :

| Type d’attribut | Exemples |
| --- | --- |
| Texte | description en français, mots-clés, mécanique du geste |
| Catégories | 65 familles (sport collectif, combat, glisse, plein air…) |
| Échelles | endurance, force, souplesse, coordination, équilibre, intensité (1–5) |
| Contraintes | impacts, contact, 9 charges articulaires (0–3), eau, météo |
| Pratique | format, lieu, solo possible, équipement, budget séance et matériel |

### Les modèles comparés

Quatre représentations ont été évaluées sur 19 scénarios de profils, 14 intentions annotées (précision@5) et des groupes de paraphrases (stabilité, indice de Jaccard) : **TF-IDF**, **SBERT MiniLM multilingue**, **CamemBERT** (sentence-camembert) et **MPNet multilingue**. Les trois transformers dépassent nettement TF-IDF (précision@5 0,87–0,90 contre 0,83 ; stabilité 0,48–0,55 contre 0,30). MiniLM a été retenu pour son compromis pertinence / taille : précision proche des modèles à 768 dimensions avec 2,3 fois moins de paramètres que MPNet. Le détail est dans [docs/modeles-nlp.md](docs/modeles-nlp.md) et dans le support de présentation.

## Démarrer

Avec Python 3.12, depuis la racine du projet.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Sur Windows PowerShell, activez l’environnement avec `.venv\Scripts\Activate.ps1`. L’ouverture du questionnaire lance la préparation de SBERT en arrière-plan. Si une recherche arrive pendant cette préparation, l’application affiche les recommandations TF-IDF et propose **Affiner avec SBERT**.

Pour activer les fonctions Gemini, copiez `.env.example` vers `.env` et renseignez `GEMINI_API_KEY` (voir [docs/assistant.md](docs/assistant.md)).

## Essayer l’application

1. Décrivez votre profil ou cliquez sur **Essayer un profil au hasard** pour remplir le questionnaire.
2. Cliquez sur **Trouver mes sports**. Chaque fiche explique un point fort et indique le lieu de pratique et le coût estimé.
3. Affinez le classement avec les **Filtres rapides**, ou ouvrez **Comparer deux sports** pour examiner deux activités proposées.
4. Utilisez **Détail du classement** pour consulter les critères et les exclusions. L’assistant dans la barre latérale permet d’affiner vos préférences.

La page **Présentation** explique les modèles avec des exemples. La page **Admin** regroupe le suivi, l’historique, les journaux et les vérifications des profils.

## Organisation du code

| Fichier | Rôle |
| --- | --- |
| `app.py` | Questionnaire Streamlit, résultats et visualisations |
| `extraction.py` | Lecture du texte : objectifs, limites, négations, routage par bloc |
| `preprocess.py` | Normalisation, mots vides, racinisation (NLTK) |
| `engine.py` | Filtrage, similarités TF-IDF / SBERT, score pondéré, explications |
| `shared.py` | Chargement et cache des modèles |
| `explain_ui.py` | Vue « Détail du classement » |
| `bonus_llm.py`, `bonus_chatbot.py`, `bonus_ui.py`, `llm_config.py` | Bonus Gemini : explications et assistant |
| `personas.py`, `gold.py`, `benchmark.py` | Profils de test, jeu d’évaluation et comparaison des modèles |
| `pages/` | Pages *Présentation* et *Admin* |

## Documentation

- [Architecture, données et calcul des recommandations](docs/architecture.md)
- [Préparation de TF-IDF et SBERT, profils et évaluation](docs/modeles-nlp.md)
- [Assistant conversationnel, explications et configuration Gemini](docs/assistant.md)

## Exécuter les tests

```bash
python -m unittest discover -s tests -v
```
