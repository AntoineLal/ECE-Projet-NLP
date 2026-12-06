"""Questionnaire et recommandations sportives. Lancement avec streamlit run app.py."""
from dataclasses import replace
from random import choice

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import bonus_ui
from ui import explain_ui
from recommender.engine import (
    BLOCK_LABELS, BLOCKS, CAP_LABEL, DEFAULT_WEIGHTS, EXPERIENCE, INTENSITY_LABEL, UserProfile,
)
from bonus.llm_config import load_settings
from evaluation.personas import DEMO_PERSONAS
from recommender.preprocess import normalize, preprocess
from recommender.shared import DEFAULT_MODEL, get_engine, start_engine
from recommender.telemetry import get_logger, log_run

st.set_page_config(page_title="Recommandation sportive", layout="wide")

BLOCK_COLORS = {"condition": "#497666", "objectifs": "#4876A1", "preferences": "#B67836", "contraintes": "#82668D"}
FORM_FIELDS = ("endurance", "force", "mobilite", "motivation", "experience", "sessions_per_week", "minutes")
QUICK_FILTER_DEFAULTS = {"quick_environment": None, "quick_solo": False, "quick_budget": None}


def load_random_profile() -> None:
    previous = st.session_state.get("demo_label")
    persona = choice([example for example in DEMO_PERSONAS if example.demo_label != previous])
    st.session_state["demo_label"] = persona.demo_label
    st.session_state["txt"] = persona.profile.text
    for field in FORM_FIELDS:
        st.session_state[field] = getattr(persona.profile, field)


def reset_quick_filters() -> None:
    st.session_state.update(QUICK_FILTER_DEFAULTS)


def render_quick_filters() -> dict:
    labels = {None: "Tous les lieux", "intérieur": "En intérieur", "extérieur": "En extérieur"}
    with st.container(border=True):
        st.markdown("**Filtres rapides**")
        place, format_col, budget_col = st.columns(3)
        environment = place.selectbox("Lieu de pratique", list(labels), format_func=labels.get, key="quick_environment")
        budget = budget_col.selectbox("Budget par séance", [None, 0, 5, 10, 15, 20, 30, 50],
                                      format_func=lambda value: "Sans filtre" if value is None else f"{value} € max",
                                      help="Le classement vérifie le tarif de départ indiqué pour chaque activité.",
                                      key="quick_budget")
        solo = format_col.checkbox("Pratique en solo", key="quick_solo")
        filters = {"quick_environment": environment, "quick_solo": solo, "quick_budget": budget}
        if filters != QUICK_FILTER_DEFAULTS:
            st.button("Effacer les filtres", key="clear_filters", on_click=reset_quick_filters)
    return filters


def price_range(minimum, maximum) -> str:
    low, high = int(minimum), int(maximum)
    return f"{low} €" if low == high else f"{low}–{high} €"


def render_profile(resolved) -> None:
    with st.expander("Vérifier mon profil"):
        preferred = resolved.formats + resolved.envs + resolved.families
        avoided = resolved.disliked_families + resolved.disliked_formats
        limits = [f"tolérance aux impacts {resolved.impact_tol}"]
        if resolved.no_contact:
            limits.append("sans contact")
        if resolved.no_water:
            limits.append("hors de l’eau")
        if resolved.no_jump:
            limits.append("sans sauts")
        if resolved.injured_joints:
            limits.append("articulations à ménager · " + ", ".join(resolved.injured_joints))
        if resolved.spare_hard or resolved.spare_soft:
            limits.append("zones à ménager · " + ", ".join(resolved.spare_hard + resolved.spare_soft))
        if resolved.p.budget_seance_max is not None:
            limits.append(f"{resolved.p.budget_seance_max} € maximum par séance")

        left, right = st.columns(2)
        left.markdown(f"**Niveau** · {resolved.exp_label.capitalize()}")
        left.markdown(f"**Rythme** · {resolved.p.sessions_per_week} séance(s) de {resolved.p.minutes} min par semaine")
        left.markdown(f"**Intensité visée** · {resolved.target_intensity:.1f}/5")
        left.caption(" · ".join(f"{CAP_LABEL[cap].capitalize()} {value}/5" for cap, value in resolved.abilities.items()))
        goals = resolved.goals + [f"zone du corps · {zone}" for zone in resolved.goal_zones]
        if goals:
            right.markdown("**Objectifs** · " + ", ".join(goals))
        if preferred:
            right.markdown("**Préférences** · " + ", ".join(preferred))
        if avoided:
            right.markdown("**À éviter** · " + ", ".join(avoided))
        right.markdown("**Limites** · " + " · ".join(limits))
        for note in resolved.notes:
            st.caption(note)


def render_recommendation(out, result, decision, settings) -> None:
    sport = result.row
    with st.container(border=True):
        title, score = st.columns([4, 1])
        title.subheader(result.name)
        title.caption(f"{sport.lieu_pratique} · Effort {INTENSITY_LABEL[int(sport.intensite_loisir_1_5)]}")
        score.metric("Affinité", f"{result.total:.0%}", help="Score relatif pour classer les activités selon votre profil.")
        st.write(sport.description_fr)

        goals = [label.split(" — ", 1)[0] for label, value in decision["criteria"]["objectifs"] if value >= 0.6]
        if goals:
            st.markdown("**Objectifs travaillés** · " + ", ".join(goals))
        elif abs(sport.intensite_loisir_1_5 - out["resolved"].target_intensity) <= 1:
            st.markdown("**Point fort** · Un niveau d’effort proche de celui indiqué dans votre profil.")
        elif sport.impacts_1_3 == 1:
            st.markdown("**Point fort** · Des impacts faibles ou rares.")
        else:
            st.markdown("**Compatibilité** · Cette activité respecte les critères d’exclusion du profil.")
        st.caption(f"Séance {price_range(sport.budget_seance_min_eur, sport.budget_seance_max_eur)}"
                   f" · {sport.format_pratique.replace('|', ', ')}")

        with st.expander("Voir la fiche et les critères"):
            for bullet in result.bullets:
                if bullet["block"] != "Sémantique":
                    st.markdown(f"**{bullet['block']}** · {bullet['text']}")
            st.caption(f"Matériel {price_range(sport.budget_equipement_min_eur, sport.budget_equipement_max_eur)}"
                       f" · {sport.equipement.replace('|', ', ')}")
            bonus_ui.render_explain_button(out, result, settings)


def render_comparison(results) -> None:
    if len(results) < 2:
        st.info("Il faut au moins deux recommandations pour comparer des sports.")
        return
    by_name = {result.name: result for result in results}
    left, right = st.columns(2)
    first = left.selectbox("Premier sport", list(by_name), key="compare_first")
    second = right.selectbox("Deuxième sport", [name for name in by_name if name != first], key="compare_second")

    rows = {}
    for name in (first, second):
        sport = by_name[name].row
        intensity = int(sport.intensite_loisir_1_5)
        rows[name] = {
            "Lieu de pratique": sport.lieu_pratique,
            "Format": sport.format_pratique.replace("|", ", "),
            "Intensité": f"{INTENSITY_LABEL[intensity].capitalize()} ({intensity}/5)",
            "Budget par séance": price_range(sport.budget_seance_min_eur, sport.budget_seance_max_eur),
            "Budget matériel": price_range(sport.budget_equipement_min_eur, sport.budget_equipement_max_eur),
            "Objectifs travaillés": sport.objectifs.replace("|", ", "),
        }
    table = pd.DataFrame(rows).rename_axis("Critère")
    st.table(table)


llm_settings = load_settings()
sbert = start_engine()
sbert_ready = sbert.done() and sbert.exception() is None and sbert.result()[0].embedder is not None
available_model = DEFAULT_MODEL if sbert_ready else "tfidf"
st.title("Quel sport vous correspond ?")
st.write("Parlez-nous de vos envies et de vos limites. Découvrez jusqu’à cinq activités adaptées à votre profil.")

defaults = UserProfile()
st.session_state.setdefault("txt", defaults.text)
for field in FORM_FIELDS:
    st.session_state.setdefault(field, getattr(defaults, field))

st.button("Essayer un profil au hasard", key="random_profile", on_click=load_random_profile,
          help="Remplit le questionnaire avec un exemple que vous pouvez modifier.")
if demo_label := st.session_state.get("demo_label"):
    st.caption(f"Dernier exemple chargé · {demo_label}")

with st.form("profil"):
    text = st.text_area("Décrivez votre profil", key="txt", height=120,
                        placeholder="J’aimerais améliorer mon endurance. Je préfère pratiquer seul, avec un budget de 10 € par séance.")
    with st.expander("Préciser mon niveau et mes disponibilités"):
        st.caption("Évaluez vos capacités de 1 à 5, de faible à excellente.")
        left, right = st.columns(2)
        with left:
            st.slider("Endurance", 1, 5, key="endurance")
            st.slider("Force", 1, 5, key="force")
            st.slider("Mobilité", 1, 5, key="mobilite")
            st.slider("Motivation", 1, 5, key="motivation")
        with right:
            st.select_slider("Niveau de pratique", list(EXPERIENCE), key="experience")
            st.slider("Séances par semaine", 1, 7, key="sessions_per_week")
            st.slider("Durée d’une séance (min)", 20, 180, step=10, key="minutes")
    submitted = st.form_submit_button("Trouver mes sports", type="primary", use_container_width=True)

with st.sidebar:
    st.caption("Les recommandations servent à découvrir des activités. Pour un avis adapté à votre santé, consultez un professionnel.")

if submitted:
    if len(text.split()) < 8:
        st.warning("Ajoutez quelques mots sur vos objectifs, vos préférences ou vos limites.")
        st.stop()
    profile = UserProfile(text=text, **{field: st.session_state[field] for field in FORM_FIELDS})
    if st.session_state.get("chat"):
        st.session_state["chat_reset_notice"] = "Nouveau profil enregistré. La conversation a été effacée."
    st.session_state["base_profile"] = profile
    st.session_state["profile"] = profile
    st.session_state["chat"] = []
    st.session_state["recommendation_model"] = available_model
    reset_quick_filters()
if "profile" not in st.session_state:
    if not sbert_ready:
        start_engine("tfidf")
    st.stop()

quick_filters = render_quick_filters()
profile = replace(st.session_state["profile"], **quick_filters)
weights = dict(DEFAULT_WEIGHTS)
model_key = st.session_state.setdefault("recommendation_model", available_model)
if model_key == "tfidf" and (sbert_ready or not sbert.done()):
    st.caption("Classement rapide par mots-clés.")
    if st.button("Affiner avec SBERT", key="enable_sbert"):
        if sbert_ready:
            st.session_state["recommendation_model"] = DEFAULT_MODEL
            st.rerun()
        st.info("SBERT se prépare en arrière-plan. Votre classement est disponible ci-dessous.")

try:
    engine, _, _ = get_engine(model_key)
    engine_mode = DEFAULT_MODEL if engine.embedder else "tfidf"
    run_key = (repr(profile), tuple(weights.items()), engine_mode)
    cached = st.session_state.get("_recommendation")
    if cached and cached[0] == run_key:
        out = cached[1]
    else:
        out = engine.recommend(profile, weights)
        log_run(profile, out, engine_mode)
        st.session_state["_recommendation"] = (run_key, out)
except Exception:
    get_logger().exception("Échec de la recommandation")
    st.error("L’analyse a échoué. Réessayez ou consultez la page Admin.")
    st.stop()

if notice := st.session_state.pop("chat_reset_notice", None):
    st.toast(notice if isinstance(notice, str) else "Nouveau profil enregistré.")
with st.sidebar:
    st.header("Affiner mon profil")
    bonus_ui.render_chat(out, profile, engine, weights, llm_settings)

R, results = out["resolved"], out["results"]
if quick_filters != QUICK_FILTER_DEFAULTS:
    st.caption(f"Activités compatibles avec vos filtres · {out['n_kept']}")
view = st.radio("Affichage des résultats", ["Recommandations", "Comparer deux sports", "Détail du classement"], horizontal=True,
                label_visibility="collapsed")
if view == "Comparer deux sports":
    render_comparison(results)
    st.stop()
if view == "Recommandations":
    st.header("Vos sports recommandés")
    if not results:
        st.info("Aucun sport ne correspond à toutes vos limites. Ajustez vos filtres ou votre profil pour réessayer.")
    elif len(results) < 5:
        st.caption(f"{len(results)} activité(s) compatible(s) avec vos limites.")
    render_profile(R)
    decisions = {item["sport_id"]: item for item in out["anatomy"] if item["in_top"]}
    for result in results:
        render_recommendation(out, result, decisions[result.sport_id], llm_settings)
    st.stop()

if engine_mode == "tfidf":
    st.caption("Le classement utilise la comparaison par mots-clés (TF-IDF).")
explain_ui.render(out, profile.text)
with st.expander("Comment votre texte a été analysé"):
    st.write("**Texte normalisé** ·", normalize(profile.text))
    st.write("**Racines des mots retenus** ·", " ".join(preprocess(profile.text)))
    st.write("**Objectifs détectés** ·", sorted(R.sig.goals), "**Préférences** ·", sorted(R.sig.prefs))
    st.write("**Limites détectées** ·", sorted(R.sig.constraints), "**Zones à ménager** ·", sorted(R.sig.spare_zones))
if not results:
    st.stop()

st.subheader("Comparer les résultats")
t1, t2, t3, t4 = st.tabs(["Scores par bloc", "Profil vs sport", "Carte des affinités", "Comparaison des méthodes NLP"])

with t1:
    fig = go.Figure()
    for b in BLOCKS:
        fig.add_bar(name=BLOCK_LABELS[b], x=[x.name for x in results],
                    y=[(x.blocks[b] or 0) * 100 for x in results], marker_color=BLOCK_COLORS[b])
    fig.update_layout(barmode="group", yaxis_title="Score (%)", yaxis_range=[0, 100], legend_orientation="h",
                      legend_y=1.15, height=420, margin=dict(t=40))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"⏱ Analyse réalisée en {out['timings']['total']:.0f} ms.")
    st.caption("Chaque note combine la fiche du sport et la proximité du texte. Le score global tient compte du poids "
               "de chaque bloc et des pénalités.")

with t2:
    pick = st.selectbox("Sport à comparer", [x.name for x in results])
    sel = next(x for x in results if x.name == pick).row
    axes = ["endurance", "force", "souplesse", "coordination", "equilibre", "intensite_loisir"]
    labels = [CAP_LABEL.get(a, "intensité") for a in axes]
    goal_cap = {"endurance": "endurance", "force": "force", "souplesse": "souplesse", "équilibre": "equilibre",
                "coordination": "coordination"}
    declared = [R.abilities.get(a) for a in ("endurance", "force", "souplesse")] + [None, None, R.target_intensity]
    wanted = [5 if any(goal_cap.get(g) == a for g in R.goals) else 0 for a in axes[:5]] + [None]
    sport_v = [sel[f"{a}_1_5"] for a in axes]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=sport_v + sport_v[:1], theta=labels + labels[:1], fill="toself", name=pick,
                                  line_color="#3B6FB6"))
    fig.add_trace(go.Scatterpolar(r=[v if v is not None else 0 for v in declared] + [declared[0]], theta=labels + labels[:1],
                                  name="Vos capacités (intensité = cible)", line=dict(color="#2E7D6B", dash="dot")))
    fig.add_trace(go.Scatterpolar(r=[v or 0 for v in wanted] + [wanted[0]], theta=labels + labels[:1], name="Objectifs visés",
                                  line=dict(color="#E0913A", dash="dash")))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 5], tickvals=[1, 2, 3, 4, 5])), height=460,
                      legend_orientation="h", legend_y=-0.1)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Coordination et équilibre ne sont pas demandés dans les échelles : seuls les objectifs les concernent.")

with t3:
    top = out["full"][out["full"]["retenu"]].head(12)
    z = [(top[b].fillna(0) * 100).tolist() for b in BLOCKS]
    fig = go.Figure(go.Heatmap(z=z, x=top["sport"], y=[BLOCK_LABELS[b] for b in BLOCKS], colorscale="Viridis",
                               zmin=0, zmax=100, text=[[f"{v:.0f}" for v in row] for row in z], texttemplate="%{text}",
                               colorbar_title="%"))
    fig.update_layout(height=360, xaxis_tickangle=-35, margin=dict(b=120))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Les 12 meilleures activités compatibles avec vos contraintes, score par bloc.")

with t4:
    st.write("Comparez les classements sur les mêmes sports compatibles avec votre profil.")
    cols = st.columns(len(out["methods"]))
    for col, (name, items) in zip(cols, out["methods"].items()):
        col.markdown(f"**{name}**")
        for i, (sp, sc) in enumerate(items, 1):
            col.write(f"{i}. {sp} — `{sc:.2f}`")
    st.caption("Le moteur hybride combine la similarité du texte avec vos échelles et les critères des fiches sportives.")
