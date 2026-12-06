"""Ressources partagées entre la page principale, l'admin et le benchmark.

Chaque modèle NLP est chargé une seule fois et mis en cache séparément (st.cache_resource).
"""
import time
from concurrent.futures import Future
from pathlib import Path
from threading import Thread

import streamlit as st

from recommender.engine import CACHE_DIR, Recommender
from recommender.telemetry import get_logger

# Les deux modèles comparés. hf=None : TF-IDF seul, sans réseau de neurones.
MODELS = {
    "tfidf": {"label": "TF-IDF seul (lexical)", "hf": None},
    "minilm": {"label": "SBERT MiniLM multilingue", "hf": "paraphrase-multilingual-MiniLM-L12-v2"},
}
DEFAULT_MODEL = "minilm"


def model_label(key: str) -> str:
    return MODELS.get(key, {}).get("label", key)


def normalize_model_key(raw: str | None) -> str:
    """Accepte les anciennes étiquettes de logs (« SBERT+TFIDF », « TFIDF ») et renvoie une clé de MODELS."""
    if raw in MODELS:
        return raw
    return {"SBERT+TFIDF": "minilm", "TFIDF": "tfidf"}.get(raw, "inconnu")


class SentenceEmbedder:
    def __init__(self, key: str):
        from huggingface_hub import try_to_load_from_cache
        from sentence_transformers import SentenceTransformer

        self.key = key
        self.name = MODELS[key]["hf"]
        weights = try_to_load_from_cache(
            f"sentence-transformers/{self.name}",
            "model.safetensors",
            cache_dir=CACHE_DIR / "huggingface" / "hub",
        )
        if isinstance(weights, str):
            try:
                self.model = SentenceTransformer(str(Path(weights).parent), local_files_only=True)
                return
            except OSError:
                # Un snapshot partiel peut contenir les poids sans le reste du modèle.
                pass
        self.model = SentenceTransformer(self.name)

    def encode(self, texts):
        return self.model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)


def build_engine(key: str):
    """Construit un moteur pour le modèle donné. Retourne (moteur, erreur, secondes)."""
    lg, t = get_logger(), time.perf_counter()
    if MODELS[key]["hf"] is None:
        return Recommender(None), None, time.perf_counter() - t
    try:
        eng = Recommender(SentenceEmbedder(key))
        lg.info("Moteur démarré avec %s", MODELS[key]["hf"])
        return eng, None, time.perf_counter() - t
    except Exception as e:  # modèle indisponible : repli TF-IDF
        lg.error("Modèle %s indisponible, repli TF-IDF : %s", key, e)
        return Recommender(None), str(e), time.perf_counter() - t


@st.cache_resource(show_spinner=False)
def start_engine(key: str = DEFAULT_MODEL) -> Future:
    """Lance une seule préparation par modèle pour le processus Streamlit."""
    pending = Future()

    def load() -> None:
        try:
            pending.set_result(build_engine(key))
        except Exception as exc:
            pending.set_exception(exc)

    Thread(target=load, name=f"sport-engine-{key}", daemon=True).start()
    return pending


def get_engine(key: str = DEFAULT_MODEL):
    """Retourne (moteur, erreur, secondes de démarrage) pour le modèle choisi, en cache."""
    pending = start_engine(key)
    if pending.done():
        return pending.result()
    with st.spinner("Préparation du moteur de recommandation…"):
        return pending.result()
