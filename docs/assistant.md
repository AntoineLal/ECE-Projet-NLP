# Assistant et explications

L’assistant dans la barre latérale aide à préciser un profil ou à poser une question sur un sport. Le moteur de recommandation calcule le classement à partir des règles, de TF-IDF et de SBERT lorsque ce modèle est disponible. Gemini intervient éventuellement pour interpréter les demandes ou rédiger des explications.

## Affiner le profil

1. `bonus/bonus_chatbot.py` analyse le message avec des règles. Si Gemini est activé, il peut aussi proposer un objet JSON décrivant l’intention et les changements.
2. Le code vérifie les types, les valeurs et le vocabulaire autorisés, puis fusionne les résultats validés.
3. Une modification du profil déclenche un nouveau classement. Les questions sur un sport utilisent les résultats déjà disponibles.
4. **Revenir à mon profil initial** efface les échanges de la session, restaure le profil du questionnaire et affiche à nouveau son classement. Un nouveau questionnaire remet également la conversation à zéro.

Lorsque la lecture par Gemini est active, l’appel peut inclure le message courant, jusqu’aux six derniers messages, un aperçu structuré du profil et les trois premiers sports proposés. Évitez de saisir des informations permettant de vous identifier.

## Explication personnalisée

Dans la fiche d’un sport, **Obtenir une explication personnalisée** s’appuie sur la fiche, les scores et le profil structuré. Le texte libre du questionnaire reste local pour cette action. Si Gemini est disponible, `bonus/bonus_llm.py` vérifie sa réponse, notamment les chiffres et les noms de sports. En cas d’indisponibilité ou de réponse rejetée, le module génère une explication à partir des résultats calculés. Une explication déjà produite est réutilisée dans la session.

## Configuration

Copiez `.env.example` vers `.env` et ajoutez une clé Gemini pour activer la génération. `GEMINI_API_KEY` peut aussi être configurée dans les secrets Streamlit.

| Variable | Rôle |
| --- | --- |
| `LLM_PROVIDER` | Fournisseur `gemini` ou `off` |
| `GEMINI_API_KEY` | Clé d’accès au service |
| `GEMINI_MODEL` | Identifiant du modèle disponible avec votre compte |
| `LLM_TIMEOUT_S` | Délai maximal d’un appel |
| `LLM_MAX_CALLS` | Budget partagé par la conversation et les explications pour chaque session |
| `LLM_CHAT_USE_LLM` | `0` pour interpréter la conversation avec les règles locales |

Avec `LLM_PROVIDER=off` ou sans clé, les explications sont calculées à partir des scores et le chat s’appuie sur les règles locales.
