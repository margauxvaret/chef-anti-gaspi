"""Chef anti-gaspi : assistant unique (interface Streamlit).

L'utilisateur dit ce qu'il a dans le frigo ou pose une question sur une recette.
L'assistant propose une recette, cite sa source, prépare une liste de courses et attend
la validation pour l'envoyer. Un mode « Avancé » (barre latérale) permet de forcer le
niveau 0, 1, 2 ou 3 pour la vidéo de démonstration et pour comparer les niveaux.

Lancer : python -m streamlit run app.py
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
    3: "Niveau 3 : assistant complet (restes + agent)",
}

st.set_page_config(page_title="Chef anti-gaspi", page_icon=None)


@st.cache_resource(show_spinner="Préparation de l'assistant (index des recettes au premier lancement)...")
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


def etat_courant(historique):
    """Dernier état du niveau 2/3 (liste de courses, envoi en attente), ou None."""
    for m in reversed(historique):
        etat = (m.get("out") or {}).get("state")
        if etat:
            return etat
    return None


def recette_de_la_liste(etat, sources):
    """Titre de la recette d'où vient la liste de courses : c'est la dernière citée."""
    for d in reversed(sources or []):
        return source(d)[0]
    for a in etat.get("articles") or []:
        if isinstance(a, dict) and a.get("recette"):
            return a["recette"]
    return None


def trace_lisible(out):
    """Les étapes de l'agent écrites en phrases courtes, pas en JSON.
    (Mode Avancé coché : la trace brute reste disponible en dessous.)"""
    phrases = []
    for pas in out.get("steps") or []:
        if pas.get("niveau3") == "suggestion à partir des restes":
            ing = ", ".join(pas.get("ingredients") or [])
            rec = ", ".join(x["id"] for x in (pas.get("recettes") or []))
            phrases.append(f"J'ai repéré tes ingrédients ({ing}) et classé les recettes du livre qui les utilisent le mieux ({rec}).")
            if pas.get("repli_sans_llm"):
                phrases.append("Le modèle n'a pas pu conseiller : je t'ai donné la liste calculée.")
        elif pas.get("niveau3") == "question déléguée au niveau 2":
            phrases.append("J'ai traité ta demande avec les outils de cuisine.")
        elif pas.get("type") == "routage" and pas.get("route", "").startswith("rag"):
            phrases.append("J'ai cherché la réponse dans le livre de recettes.")
        elif pas.get("type") == "confirmation":
            d = pas.get("decision")
            phrases.append("Tu as validé l'envoi." if d == "oui" else "Tu as annulé l'envoi." if d == "non" else "Envoi annulé.")
        elif pas.get("type") == "recherche_initiale":
            phrases.append("J'ai cherché dans le livre de recettes.")
        else:
            for o in pas.get("outils") or []:
                nom = o.get("outil")
                if nom == "rechercher_recettes":
                    q = (o.get("arguments") or {}).get("requete", "")
                    phrases.append(f"J'ai cherché « {q} » dans le livre de recettes.")
                elif nom == "ajouter_recette":
                    r = (o.get("arguments") or {}).get("recette") or (o.get("arguments") or {}).get("titre", "")
                    p = (o.get("arguments") or {}).get("personnes") or (o.get("arguments") or {}).get("portions")
                    phrases.append(f"J'ai préparé la liste de courses pour {r}" + (f" ({p} personnes)." if p else "."))
                elif nom == "ajouter_a_la_liste":
                    phrases.append("J'ai ajouté un article à la liste.")
                elif nom == "convertir_unites":
                    phrases.append("J'ai converti une unité.")
                elif nom == "chercher_produit":
                    q = (o.get("arguments") or {}).get("nom") or (o.get("arguments") or {}).get("requete", "")
                    phrases.append(f"J'ai cherché « {q} » dans Open Food Facts.")
                elif nom == "envoyer_liste":
                    phrases.append("J'ai demandé la confirmation d'envoi.")
    return phrases


def repondre(question, niveau, etat=None, libelle=None):
    """Un tour de conversation. Niveaux 2 et 3 reçoivent l'état précédent."""
    msg = {"question": libelle or question, "niveau": niveau}
    try:
        mod = charger(niveau)
        with st.spinner("Le Chef réfléchit..."):
            msg["out"] = mod.answer(question, etat) if niveau in (2, 3) else mod.answer(question)
    except Exception as e:
        msg["erreur"] = f"Erreur : {type(e).__name__}: {e}"
    return msg


def afficher(msg, i, derniere, avance):
    if msg.get("erreur"):
        st.error(msg["erreur"]); return
    out = msg["out"]
    st.markdown(out.get("answer") or "(réponse vide)")

    sources = out.get("sources") or []
    if sources:
        with st.expander(f"Recettes citées ({len(sources)})"):
            for d in sources:
                titre, url = source(d)
                st.markdown(f"- [{titre}]({url})" if url else f"- {titre}")

    etat = out.get("state") or {}
    liste = etat.get("shopping_list")
    if liste:
        rec = recette_de_la_liste(etat, sources)
        st.markdown(f"**Liste de courses** ({rec})" if rec else "**Liste de courses**")
        for it in liste:
            st.markdown(f"- {it if isinstance(it, str) else json.dumps(it, ensure_ascii=False)}")
        if etat.get("sent") and out.get("arret") == "confirmation":
            st.success("Liste envoyée.")
        elif etat.get("pending_confirmation") and not derniere:
            st.caption("Envoi non confirmé.")
        elif etat.get("pending_confirmation"):
            col1, col2 = st.columns(2)
            action = None
            if col1.button("✅ Valider l'envoi", key=f"valider_{i}", type="primary"):
                action = ("oui", "✅ Valider l'envoi")
            if col2.button("✖ Annuler", key=f"annuler_{i}"):
                action = ("non", "✖ Annuler")
            if action:
                st.session_state.historique.append(repondre(action[0], msg["niveau"], etat, libelle=action[1]))
                st.rerun()

    phrases = trace_lisible(out)
    if phrases:
        with st.expander("Comment j'ai procédé"):
            for p in phrases:
                st.markdown(f"- {p}")

    tokens = (out.get("tokens_in") or 0) + (out.get("tokens_out") or 0)
    legende = f"{tokens} tokens · {out.get('latency', 0):.1f} s"
    if avance:
        legende = f"{NIVEAUX[msg['niveau']]} · " + legende
    st.caption(legende)

    if avance and out.get("steps"):
        with st.expander("Trace brute (JSON, mode avancé)"):
            st.json(out["steps"], expanded=False)


# ------- interface
st.title("Chef anti-gaspi")
st.caption("Dis-moi ce qu'il te reste dans le frigo, je te propose une recette sympa pour ne rien gaspiller.")

st.sidebar.markdown("### Chef anti-gaspi")
if st.sidebar.button("Nouvelle conversation"):
    st.session_state.historique = []
st.sidebar.caption("Recettes du livre de cuisine Wikilivres (CC BY-SA) ; produits Open Food Facts.")
with st.sidebar.expander("Avancé (démo, évaluation)"):
    niveau = st.radio("Niveau à utiliser", list(NIVEAUX), format_func=NIVEAUX.get, index=3,
                      help="Par défaut, assistant complet (niveau 3). Les autres niveaux servent à la vidéo et à la comparaison.")
    avance = st.checkbox("Afficher le niveau choisi, la trace brute et les coûts", value=False)
st.sidebar.caption(f"Modèle : {os.getenv('LLM_MODEL', 'qwen2.5:3b')}")

historique = st.session_state.setdefault("historique", [])
for i, m in enumerate(historique):
    with st.chat_message("user"):
        st.markdown(m["question"])
    with st.chat_message("assistant"):
        afficher(m, i, derniere=(i == len(historique) - 1), avance=avance)

question = st.chat_input("Ex. : « il me reste des aubergines et des tomates » ou « combien de temps cuire la moussaka ? »")
if question:
    etat = etat_courant(historique) if niveau in (2, 3) else None
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        historique.append(repondre(question, niveau, etat))
    st.rerun()