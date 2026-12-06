"""Interface Streamlit des bonus IA : bouton d'explication (bonus A) et espace de conversation (bonus B).

Ce module ne calcule rien : il affiche les résultats de `bonus_llm` et `bonus_chatbot`, en séparant clairement :
    - les scores calculés par le moteur NLP ;
    - les explications générées par l'IA (étiquetées comme telles) ;
    - le profil actualisé (objectifs, préférences souples, contraintes strictes) ;
    - les changements depuis la dernière réponse, et le nouveau top 3 avec ses raisons.
"""
import streamlit as st

from bonus import bonus_chatbot as bc
from bonus import bonus_llm as bl
from bonus.llm_config import LLMSettings

ASSISTANT_INTRO = ("Une préférence à ajouter ou une question sur un sport ? "
                   "Essayez « Je préfère pratiquer en intérieur » ou « Pourquoi ce sport ? ».")


def _budget(settings: LLMSettings) -> bl.CallBudget:
    if "llm_budget" not in st.session_state:
        st.session_state["llm_budget"] = bl.CallBudget(settings.max_calls_per_session)
    return st.session_state["llm_budget"]


# ------------------------------------------------------------------ bonus A
def render_explain_button(out: dict, res, settings: LLMSettings) -> None:
    """Explication personnalisée d'une recommandation."""
    cache = st.session_state.setdefault("ia_cache", {})
    key = bl.cache_key(out, res.name, settings)
    clicked = st.button("Obtenir une explication personnalisée", key=f"ia_btn_{res.sport_id}",
                        help="Une explication rédigée à partir des scores déjà calculés.")
    if clicked and key not in cache:
        with st.spinner("Rédaction de l'explication…"):
            cache[key] = bl.explain_sport(out, res.name, settings, budget=_budget(settings))
    if key not in cache:
        return
    ex = cache[key]
    if ex["source"] == "llm":
        st.caption("Explication rédigée avec Gemini à partir des résultats du classement.")
    else:
        st.caption("Explication calculée à partir des résultats du classement.")
    st.write(ex["text"])


# ------------------------------------------------------------------ bonus B : affichage d'une réponse
def _render_profile(view: dict) -> None:
    st.markdown("**Profil actualisé**")
    st.write("• **Objectifs retenus** : " + (", ".join(view["objectifs"]) or "aucun"))
    st.write("• **Préférences (souples, elles favorisent sans exclure)** : " + (" ; ".join(view["preferences"]) or "aucune"))
    st.write("• **Contraintes strictes (jamais contournées)** : " + (" ; ".join(view["contraintes_strictes"]) or "aucune"))


def _render_top(card: dict) -> None:
    st.markdown("**Nouvelles recommandations (moteur NLP)**")
    if card["n_kept"] == 0:
        st.error("Aucun sport du dataset ne respecte toutes vos contraintes. Aucune n'a été relâchée automatiquement.")
        if card["suggestions"]:
            st.markdown("Si vous acceptez de modifier une contrainte, voici ce que cela permettrait (sans l'appliquer) :")
            for s in card["suggestions"]:
                st.write("• " + s)
        return
    for row in card["top"]:
        with st.container(border=True):
            st.markdown(f"**{row['rang']}. {row['sport']}** — score global **{row['score']} %**")
            st.caption("Blocs : " + " · ".join(f"{k} {v} %" for k, v in row["blocs"].items() if v is not None))
            st.write("Critères de correspondance : " + (", ".join(row["criteres"]) or "aucun critère marqué"))
    cmp = card["comparison"]
    if cmp["identique"]:
        st.caption("Le top 3 est identique à la réponse précédente.")
    for e in cmp["entrees"]:
        st.write(f"➕ **Entre dans le top 3 : {e['sport']}** — " + " ; ".join(e["raisons"]))
    for s in cmp["sorties"]:
        st.write(f"➖ **Sort du top 3 : {s['sport']}** — " + " ; ".join(s["raisons"]))


def _render_card(card: dict) -> None:
    """Affiche une mise à jour complète : profil, changements, nouvelles recommandations."""
    _render_profile(card["view"])
    if card["changes"]:
        st.markdown("**Changements depuis la dernière réponse**")
        for c in card["changes"]:
            st.write("• " + c)
    if card["contradictions"]:
        st.markdown("**Contradictions résolues** (la dernière information prime)")
        for c in card["contradictions"]:
            st.write("• " + c)
    if card["rejected"]:
        st.caption("Informations non retenues (hors du contrat, valeur invalide) : " + " ; ".join(card["rejected"][:4]))
    _render_top(card)


# ------------------------------------------------------------------ bonus B : conversation
def _reset_chat() -> None:
    st.session_state["profile"] = bc.reset_profile(st.session_state["base_profile"])
    st.session_state["chat"] = []
    st.session_state["chat_reset_notice"] = "Profil de départ rétabli. La conversation a été effacée."


def render_chat(out: dict, profile, engine, weights: dict, settings: LLMSettings) -> None:
    """Espace de conversation. Une modification valide met le profil à jour et relance le moteur."""
    chat = st.session_state.setdefault("chat", [])
    if settings.provider == "gemini" and settings.has_gemini_key and settings.chat_use_llm:
        st.caption("Gemini peut interpréter votre demande. Évitez les informations qui permettent de vous identifier.")
    if chat:
        st.button("Revenir à mon profil initial", key="reset_chat", on_click=_reset_chat,
                  help="Efface la conversation et rétablit le profil du questionnaire.")

    if not chat:
        st.caption(ASSISTANT_INTRO)
    else:
        with st.container(height=360):
            for message in chat:
                with st.chat_message(message["role"]):
                    if message.get("text"):
                        st.markdown(message["text"])
                    for question in message.get("precisions", []):
                        st.write(question)
                    if any(message.get(key) for key in ("interpretations", "tag", "card")):
                        with st.expander("Détail de la réponse"):
                            for item in message.get("interpretations", []):
                                st.write("• " + item["comprend"])
                            if message.get("card"):
                                _render_card(message["card"])
                            if message.get("tag"):
                                st.caption(message["tag"])

    msg = st.chat_input("Ex. : je ne veux aucun sport aquatique…")
    if not msg:
        return
    history = [{"role": m["role"], "text": m.get("text", "")} for m in chat if m.get("text")]
    res = bc.process_message(msg, profile, out, engine, weights, settings, budget=_budget(settings), history=history)
    tag = f"Lecture : {res['source']}" + (f" · {res['note']}" if res.get("note") else "")
    chat.append({"role": "user", "text": msg})
    if res["kind"] == "maj":
        card = {"view": res["view"], "changes": res["changes"], "contradictions": res["contradictions"],
                "rejected": res["rejected"], "precisions": res["precisions"], "n_kept": res["n_kept"],
                "suggestions": res["suggestions"], "comparison": res["comparison"],
                "top": bc.top_summary(res["out"])}
        chat.append({"role": "assistant", "text": res["text"], "tag": tag,
                     "card": card, "kind": "maj", "interpretations": res["interpretations"]})
        st.session_state["profile"] = res["profile"]
        st.rerun()  # la page est relancée : le top 5 affiché correspond au nouveau profil
    chat.append({"role": "assistant", "text": res["text"], "tag": tag, "kind": res["kind"],
                 "precisions": res.get("precisions", []), "interpretations": res.get("interpretations", [])})
    st.rerun()
