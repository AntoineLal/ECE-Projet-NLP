"""Suivi des recommandations, historique et évaluation du moteur."""
import os
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation.benchmark import read_benchmarks, run_benchmark, run_model  # noqa: E402
from recommender.engine import BLOCK_LABELS, DEFAULT_WEIGHTS, UserProfile  # noqa: E402
from recommender.shared import DEFAULT_MODEL, MODELS, get_engine, model_label, normalize_model_key  # noqa: E402
from recommender.telemetry import APP_LOG, RUNS, read_runs  # noqa: E402

st.set_page_config(page_title="Administration", layout="wide")

password = os.environ.get("ADMIN_PASSWORD")
if password and not st.session_state.get("_admin_ok"):
    st.title("Accès administrateur")
    typed = st.text_input("Mot de passe", type="password")
    if typed == password:
        st.session_state["_admin_ok"] = True
        st.rerun()
    st.stop()


def run_label(run: dict) -> str:
    date = datetime.fromtimestamp(run["ts"]).strftime("%d/%m/%Y %H:%M:%S")
    return f"{date} · {run['id']}"


def filter_runs(runs: list[dict], *, section: str) -> list[dict]:
    periods = {"Toutes les dates": None, "7 derniers jours": 7, "30 derniers jours": 30, "90 derniers jours": 90}
    model_keys = sorted({normalize_model_key(run.get("engine")) for run in runs})
    left, right = st.columns(2)
    period = left.selectbox("Période", periods, key=f"{section}_period")
    model = right.selectbox("Modèle", [None, *model_keys], key=f"{section}_model",
                            format_func=lambda key: model_label(key) if key else "Tous les modèles")
    days = periods[period]
    cutoff = (datetime.now() - timedelta(days=days)).timestamp() if days else 0
    return [run for run in runs if run["ts"] >= cutoff
            and (model is None or normalize_model_key(run.get("engine")) == model)]


def show_monitoring(runs: list[dict]) -> None:
    if not runs:
        st.info("Aucune recommandation pour cette période et ce modèle.")
        return
    durations = [run["timings_ms"]["total"] for run in runs]
    left, middle, right = st.columns(3)
    left.metric("Analyses", len(runs))
    middle.metric("Temps médian", f"{np.median(durations):.0f} ms")
    right.metric("Temps au 95ᵉ percentile", f"{np.percentile(durations, 95):.0f} ms")

    top = Counter(sport["name"] for run in runs for sport in run["top"])
    if top:
        rows = pd.DataFrame(top.most_common(10)[::-1], columns=["Sport", "Recommandations"])
        chart = px.bar(rows, x="Recommandations", y="Sport", orientation="h", title="Sports les plus proposés")
        st.plotly_chart(chart, use_container_width=True)

    with st.expander("Temps par étape"):
        timings = pd.DataFrame([run["timings_ms"] for run in runs]).drop(columns="total")
        st.dataframe(timings.agg(["median", "max"]).T.round(1)
                     .rename(columns={"median": "Médiane (ms)", "max": "Maximum (ms)"}))


def choose_run(runs: list[dict], label: str, *, key: str) -> dict:
    by_id = {run["id"]: run for run in reversed(runs)}
    selected = st.selectbox(label, list(by_id), format_func=lambda run_id: run_label(by_id[run_id]), key=key)
    return by_id[selected]


def restore_profile(run: dict) -> UserProfile:
    return UserProfile(text=run["text"], **run["profile"])


def show_history(runs: list[dict]) -> None:
    if not runs:
        st.info("Aucune recommandation pour cette période et ce modèle.")
        return
    rows = [{
        "Analyse": run_label(run),
        "Modèle": model_label(normalize_model_key(run.get("engine"))),
        "Première recommandation": run["top"][0]["name"] if run["top"] else "—",
        "Activités écartées": run["n_excluded"],
        "Temps (ms)": run["timings_ms"]["total"],
    } for run in reversed(runs)]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, height=260)

    run = choose_run(runs, "Analyse à consulter", key="history_run")
    st.text(run["text"])
    old_top = [item["name"] for item in run["top"]]
    st.markdown("**Classement enregistré**")
    st.write(" · ".join(old_top) if old_top else "Aucun sport compatible.")
    with st.expander("Signaux détectés et exclusions"):
        st.json({"signaux": run["signals"], "exclusions": run["excluded"], "temps_ms": run["timings_ms"]}, expanded=False)

    if st.button("Rejouer cette analyse"):
        model_key = normalize_model_key(run.get("engine"))
        engine, error, _ = get_engine(model_key if model_key in MODELS else DEFAULT_MODEL)
        if error:
            st.warning("SBERT indisponible pour ce rejeu. Le moteur utilise TF-IDF.")
        new = engine.recommend(restore_profile(run), run["weights"])
        new_top = [result.name for result in new["results"]]
        if old_top == new_top:
            st.success("Le classement correspond au résultat enregistré.")
        else:
            st.warning("Le classement a changé depuis cette analyse.")
            size = max(len(old_top), len(new_top))
            st.dataframe(pd.DataFrame({
                "Rang": range(1, size + 1),
                "Enregistré": old_top + ["—"] * (size - len(old_top)),
                "Recalculé": new_top + ["—"] * (size - len(new_top)),
            }), hide_index=True, use_container_width=True)


def show_logs() -> None:
    left, right = st.columns(2)
    levels = left.multiselect("Niveaux", ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], default=["WARNING", "ERROR"])
    query = right.text_input("Rechercher dans les journaux").strip().casefold()
    lines = APP_LOG.read_text(encoding="utf-8").splitlines() if APP_LOG.exists() else []
    visible = [line for line in lines if any(f"| {level} |" in line for level in levels) and query in line.casefold()]
    st.caption(f"{min(len(visible), 200)} ligne(s) affichée(s) sur {len(visible)} après filtrage.")
    st.code("\n".join(visible[-200:]) or "Aucune ligne.", language=None, height=320)
    for path, label in [(APP_LOG, "Télécharger les journaux"), (RUNS, "Télécharger les analyses")]:
        if path.exists():
            st.download_button(label, path.read_bytes(), file_name=path.name)


def show_tests() -> None:
    model = st.selectbox("Modèle à vérifier", list(MODELS), format_func=model_label)
    if st.button("Vérifier les profils", type="primary"):
        engine, error, _ = get_engine(model)
        with st.spinner("Vérification des classements…"):
            rows = run_model(engine)
        st.session_state["admin_persona_report"] = (model, rows, bool(error))
    report = st.session_state.get("admin_persona_report")
    if report and report[0] == model:
        _, rows, fallback = report
        if fallback:
            st.warning("SBERT indisponible. Ces résultats utilisent TF-IDF.")
        passed = sum(row["ok"] for row in rows)
        notice = st.success if passed == len(rows) else st.warning
        notice(f"{passed} sur {len(rows)} scénarios validés.")
        failed_only = st.checkbox("Afficher uniquement les échecs")
        st.dataframe(pd.DataFrame([{
            "Résultat": "Validé" if row["ok"] else "À revoir",
            "Scénario": row["persona"],
            "Sports proposés": " · ".join(row["top5"]),
            "Temps (ms)": row["ms"],
        } for row in rows if not failed_only or not row["ok"]],
            columns=["Résultat", "Scénario", "Sports proposés", "Temps (ms)"]),
            hide_index=True, use_container_width=True)


def show_benchmarks() -> None:
    st.subheader("Comparer les modèles")
    if st.button("Lancer la comparaison"):
        progress = st.progress(0, text="Évaluation des modèles…")

        def update(index, count, key):
            progress.progress(index / count, text=f"Évaluation · {model_label(key)}")

        run_benchmark(engines={key: get_engine(key) for key in MODELS}, progress=update)
        progress.empty()
        st.success("Comparaison enregistrée.")

    history = read_benchmarks()
    if not history:
        st.caption("Lancez une comparaison pour afficher les résultats.")
        return
    index = st.selectbox("Rapport", list(range(len(history) - 1, -1, -1)),
                         format_func=lambda i: datetime.fromtimestamp(history[i]["ts"]).strftime("%d/%m/%Y %H:%M:%S"))
    report = history[index]
    models = report["models"]
    summary = [{
        "Modèle": model["label"],
        "Scénarios validés": f"{model['pass']}/{model['n']}",
        "Précision@5": model.get("p5_mean"),
        "Robustesse": model.get("para_stability"),
        "Temps moyen (ms)": model["ms_mean"],
        "Mode de secours": "TF-IDF" if model.get("fallback") else "—",
    } for model in models.values()]
    st.dataframe(pd.DataFrame(summary), hide_index=True, use_container_width=True)
    st.caption("La précision mesure la présence des catégories attendues. La robustesse mesure l’accord entre paraphrases.")

    with st.expander("Détail des classements comparés"):
        first = next(iter(models.values()))
        dataset = st.radio("Jeu de vérification", ["personas", "gold", "para"], horizontal=True,
                           format_func={"personas": "Scénarios", "gold": "Intentions", "para": "Paraphrases"}.get)
        field = {"personas": "persona", "gold": "intent", "para": "group"}[dataset]
        items = [item[field] for item in first.get(dataset, [])]
        if not items:
            st.info("Ce rapport ne contient pas ce jeu de vérification.")
            return
        item_name = st.selectbox("Exemple", items, key=f"benchmark_{dataset}")
        rows = []
        for model in models.values():
            item = next((row for row in model.get(dataset, []) if row[field] == item_name), None)
            if item:
                tops = item.get("tops", [item.get("top5", [])])
                rows.append({"Modèle": model["label"], **{f"Classement {i}": " · ".join(top)
                                                         for i, top in enumerate(tops, 1)}})
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def show_advanced(runs: list[dict]) -> None:
    tool = st.selectbox("Outil", ["Catalogue", "Carte des sports", "Effet des poids"])
    if tool == "Catalogue":
        engine, _, _ = get_engine("tfidf")
        st.dataframe(engine.df.filter(items=["nom_sport", "categories", "environnement", "impacts_1_3",
                                             "intensite_loisir_1_5", "contact", "budget_seance_min_eur"]),
                     hide_index=True, use_container_width=True, height=380)
        return

    engine, _, _ = get_engine()
    if tool == "Carte des sports":
        if engine.embedder is None:
            st.info("La carte nécessite SBERT.")
            return
        from sklearn.decomposition import PCA

        projection = PCA(2, random_state=0)
        xy = projection.fit_transform(engine.emb["desc"])
        rows = pd.DataFrame({"PC1": xy[:, 0], "PC2": xy[:, 1], "Sport": engine.df.nom_sport,
                             "Famille": engine.df.categories_l.map(lambda tags: tags[0] if tags else "—")})
        fig = px.scatter(rows, x="PC1", y="PC2", color="Famille", hover_name="Sport")
        if runs and st.checkbox("Superposer un profil"):
            run = choose_run(runs, "Analyse à superposer", key="map_run")
            x, y = projection.transform(engine.embedder.encode([run["text"]]))[0]
            fig.add_trace(go.Scatter(x=[x], y=[y], name="Profil", mode="markers", marker={"symbol": "x", "size": 14}))
        st.plotly_chart(fig, use_container_width=True)
        return

    if not runs:
        st.info("Choisissez une période et un modèle qui contiennent des analyses.")
        return
    run = choose_run(runs, "Analyse de référence", key="weight_run")
    cols = st.columns(len(DEFAULT_WEIGHTS))
    weights = {block: col.slider(BLOCK_LABELS[block], 0, 100, int(value * 100), 5)
               for col, (block, value) in zip(cols, DEFAULT_WEIGHTS.items())}
    if not any(weights.values()):
        st.info("Donnez un poids supérieur à zéro à au moins un critère.")
        return
    result = engine.recommend(restore_profile(run), weights)
    previous = {sport["name"]: rank for rank, sport in enumerate(run["top"], 1)}
    st.dataframe(pd.DataFrame([{
        "Rang": rank, "Sport": sport.name, "Affinité": f"{sport.total:.0%}",
        "Rang enregistré": previous.get(sport.name, "Hors classement"),
    } for rank, sport in enumerate(result["results"], 1)]), hide_index=True, use_container_width=True)


st.title("Administration")
section = st.radio("Section", ["Suivi", "Historique et logs", "Tests et modèles"], horizontal=True,
                   label_visibility="collapsed")
if section == "Suivi":
    runs = filter_runs(read_runs(), section="monitoring")
    show_monitoring(runs)
    if st.checkbox("Afficher les outils avancés"):
        show_advanced(runs)
elif section == "Historique et logs":
    view = st.radio("Consulter", ["Analyses", "Journaux"], horizontal=True)
    if view == "Analyses":
        show_history(filter_runs(read_runs(), section="history"))
    else:
        show_logs()
else:
    show_tests()
    show_benchmarks()
