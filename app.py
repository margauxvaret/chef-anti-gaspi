"""Interface Streamlit de Chef anti-gaspi.

Lancer : python -m streamlit run app.py
Chaque question est traitée seule (pas de mémoire de la conversation) : c'est le contrat answer(question) -> dict
commun à tous les niveaux. L'interface affiche la réponse, les sources citées, les étapes de l'agent,
le coût (tokens, latence) et la liste de courses quand le niveau 2 la remplit.
"""
import importlib
import json
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
CORPUS = Path(os.getenv("CORPUS_DIR", ROOT / "data" / "corpus"))

NIVEAUX = {
    0: "Niveau 0 : LLM seul",
    1: "Niveau 1 : RAG sur les recettes",
    2: "Niveau 2 : agent (outils + liste de courses)",
    3: "Niveau 3 : suggestion à partir des restes",
}

st.set_page_config(page_title="Chef anti-gaspi", page_icon=None)


@st.cache_resource(show_spinner="Chargement du niveau (index des recettes au premier lancement)...")
def charger(niveau):
    mod = importlib.import_module(f"src.level{niveau}")
    getattr(mod, "warmup", lambda: None)()
    return mod


def source(doc_id):
    """Titre et lien d'une recette du corpus."""
    try:
        d = json.loads((CORPUS / f"{doc_id}.json").read_text(encoding="utf-8"))
        return d.get("title", doc_id), d.get("url")
    except (OSError, ValueError):
        return doc_id, None


def afficher(msg):
    if msg.get("erreur"):
        st.error(msg["erreur"])
        return
    out = msg["out"]
    st.markdown(out.get("answer") or "(réponse vide)")
    tokens = (out.get("tokens_in") or 0) + (out.get("tokens_out") or 0)
    st.caption(f"{NIVEAUX[msg['niveau']]} · {tokens} tokens · {out.get('latency', 0):.1f} s")

    sources = out.get("sources") or []
    if sources:
        with st.expander(f"Sources citées ({len(sources)})"):
            for d in sources:
                titre, url = source(d)
                st.markdown(f"- [{titre}]({url})" if url else f"- {titre}")

    etat = out.get("state") or {}
    liste = etat.get("shopping_list")
    if liste:
        st.markdown("**Liste de courses**")
        for it in liste:
            st.markdown(f"- {it if isinstance(it, str) else json.dumps(it, ensure_ascii=False)}")
        if etat.get("sent"):
            st.success("Liste envoyée.")
        elif etat.get("pending_confirmation"):
            st.warning("En attente de ta validation : rien n'a été envoyé.")

    if out.get("steps"):
        with st.expander(f"Étapes ({len(out['steps'])})"):
            st.json(out["steps"], expanded=False)


st.title("Chef anti-gaspi")
st.caption(f"Recettes Wikilivres (CC BY-SA) · produits Open Food Facts · modèle : {os.getenv('LLM_MODEL', 'qwen2.5:3b')}")

niveau = st.sidebar.radio("Niveau", list(NIVEAUX), format_func=NIVEAUX.get, index=1)
if st.sidebar.button("Effacer la conversation"):
    st.session_state.historique = []
st.sidebar.caption("Chaque question est traitée seule, sans mémoire des précédentes.")

historique = st.session_state.setdefault("historique", [])
for m in historique:
    with st.chat_message("user"):
        st.markdown(m["question"])
    with st.chat_message("assistant"):
        afficher(m)

question = st.chat_input("Que reste-t-il dans ton frigo ? Pose ta question de cuisine")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        msg = {"question": question, "niveau": niveau}
        try:
            mod = charger(niveau)
            with st.spinner("Le modèle réfléchit..."):
                msg["out"] = mod.answer(question)
        except Exception as e:  # une panne s'affiche, elle ne fait pas planter l'interface
            msg["erreur"] = f"Erreur : {type(e).__name__}: {e}"
        afficher(msg)
    historique.append(msg)