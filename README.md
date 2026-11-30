# Recommandation d’activités sportives

Ce projet ECE propose jusqu’à cinq activités à partir d’un profil rédigé en français. Il compare les objectifs, le niveau, les préférences et les limites de la personne aux fiches de 146 sports.

## Démarrer

Avec Python 3.12, depuis la racine du projet.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Sur Windows PowerShell, activez l’environnement avec `.venv\Scripts\Activate.ps1`. L’ouverture du questionnaire lance la préparation de SBERT en arrière-plan. Si une recherche arrive pendant cette préparation, l’application affiche les recommandations TF-IDF et propose **Affiner avec SBERT**.

## Essayer l’application

1. Décrivez votre profil ou cliquez sur **Essayer un profil au hasard** pour remplir le questionnaire.
2. Cliquez sur **Trouver mes sports**. Chaque fiche explique un point fort et indique le lieu de pratique et le coût estimé.
3. Affinez le classement avec les **Filtres rapides**, ou ouvrez **Comparer deux sports** pour examiner deux activités proposées.
4. Utilisez **Détail du classement** pour consulter les critères et les exclusions. L’assistant dans la barre latérale permet d’affiner vos préférences.

La page **Présentation** explique les modèles avec des exemples. La page **Admin** regroupe le suivi, l’historique, les journaux et les vérifications des profils.

## Documentation

- [Architecture, données et calcul des recommandations](docs/architecture.md)
- [Préparation de TF-IDF et SBERT, profils et évaluation](docs/modeles-nlp.md)
- [Assistant conversationnel, explications et configuration Gemini](docs/assistant.md)

## Exécuter les tests

```bash
python -m unittest discover -s tests -v
```
