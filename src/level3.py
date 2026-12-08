"""Niveau 3 : extension « suggestion à partir des restes » (le cœur du sujet anti-gaspi).

Constat (niveaux 1 et 2) : ils répondent bien aux questions précises, mais s'abstiennent devant
« j'ai des aubergines, que faire ? » : aucun extrait ne « contient la réponse ».

Principe : si la demande ressemble à une demande de restes ET contient au moins un ingrédient connu du
corpus, le CODE classe les recettes selon les ingrédients de l'utilisateur qu'elles utilisent (couverture
pondérée par l'IDF), puis le LLM présente les meilleures à partir de leurs extraits. Toute autre question est
déléguée telle quelle au niveau 2 : l'extension ne peut donc pas dégrader les résultats déjà mesurés.

Réglages (variables d'environnement) :
    RESTES_TOP        nombre de recettes proposées (défaut 3)
    RESTES_DOC_CHARS  longueur de l'extrait donné au LLM pour chaque recette (défaut 300)
"""
import importlib
import math
import os
import re
import time
from collections import Counter

from src import level1 as rag
from src import llm

TOP = int(os.getenv("RESTES_TOP", "3"))
DOC_CHARS = int(os.getenv("RESTES_DOC_CHARS", "300"))
MAX_DF = 0.6  # un mot présent dans plus de 60 % des recettes n'est pas un ingrédient discriminant

# Pages d'index de Wikilivres (listes de recettes, pas des recettes) : jamais proposées, absentes des statistiques.
EXCLUS_TITRES = ("intersection de recettes", "cuisine algerienne", "recettes grecque")

# Actions et tâches du niveau 2 : jamais détournées vers les suggestions.
ACTIONS = re.compile(r"\b(ajoute|envoie|prepare|cherche|convertis)\b|liste de courses|thermostat|open food facts")

# Formulations d'une demande de restes (texte normalisé : minuscules, sans accents).
CUES = re.compile(
    r"qu'est-ce que je peux|que puis-je|que peux-je|que faire|quoi faire|quoi cuisiner|quoi preparer|quoi manger|"
    r"(une|des) recettes? avec|recette pour|idees?\b|conseille|propose|il me reste|"
    r"j'ai (des|du|de la|de l'|un|une|plein|encore|quelques|trop)|dans mon frigo|dans mon placard|"
    r"mes restes|restes? (de|du|des)|que cuisiner|cuisiner avec|faire avec"
)

# Mots de la demande qui ne sont pas des ingrédients.
NOISE = set(
    "ai avons ont reste restes restant frigo placard cuisine cuisiner cuisinier recette recettes idee idees "
    "conseille conseiller conseil propose proposer proposes manger preparer plat plats repas soir midi "
    "peux pourrais pourrait voudrais veux dois aide aider chef gaspi gaspillage anti encore plein beaucoup "
    "peu bien bon bonne quelque quelques trop qu aujourd hui presque rien moi toi me te ca cela ceci tout tous "
    "toute toutes autre autres meme fais".split()
)

SYSTEM = (
    "Tu es un chef anti-gaspi. On te donne les recettes déjà choisies pour l'utilisateur, avec ce qu'elles "
    "utilisent de ses ingrédients. Choisis-en UNE à cuisiner en premier : écris son nom exact, puis une phrase "
    "de justification fondée uniquement sur les ingrédients indiqués. Deux phrases maximum, en français, "
    "sans liste, sans numéro, sans rien inventer."
)


def stem(t):
    """Singulier approximatif : « aubergines » et « aubergine » deviennent le même mot."""
    return t[:-1] if len(t) > 3 and t[-1] in "sx" else t


NOISE_STEMS = {stem(w) for w in NOISE}

_STATS = None


def _stats():
    """Pour chaque recette : ses mots (au singulier) et leur nombre ; pour le corpus : fréquence de chaque mot."""
    global _STATS
    if _STATS is None:
        docs = {}
        for c in rag.get_index().chunks:
            if any(x in rag.norm(rag.short_title(c["title"])) for x in EXCLUS_TITRES):
                continue
            d = docs.setdefault(c["doc_id"], {"title": c["title"], "texts": [], "count": Counter()})
            d["texts"].append(c["text"])
            d["count"].update(stem(t) for t in rag.tokenize(c["text"]))
        df = Counter()
        for d in docs.values():
            df.update(d["count"].keys())
        _STATS = {"docs": docs, "df": df, "n": len(docs)}
    return _STATS


def warmup():
    _stats()
    try:
        getattr(importlib.import_module("src.level2"), "warmup", lambda: None)()
    except ImportError:
        pass


def ingredients(question):
    """Ingrédients repérés dans la demande : [(mot tel qu'écrit, mot au singulier)], sans doublon."""
    st = _stats()
    vus, out = set(), []
    for t in rag.tokenize(question):
        s = stem(t)
        if s in NOISE_STEMS or s in vus or s not in st["df"] or st["df"][s] / st["n"] > MAX_DF:
            continue
        vus.add(s)
        out.append((t, s))
    return out


def est_restes(question):
    q = rag.norm(question)
    return bool(CUES.search(q)) and not ACTIONS.search(q) and bool(ingredients(question))


def classer(ings, k=TOP):
    """Recettes classées par part (pondérée par l'IDF) des ingrédients de l'utilisateur qu'elles utilisent."""
    st = _stats()
    poids = {s: math.log((st["n"] + 1) / (st["df"][s] + 0.5)) for _, s in ings}
    total = sum(poids.values()) or 1.0
    res = []
    for doc_id, d in st["docs"].items():
        trouves = [(t, s) for t, s in ings if d["count"].get(s)]
        if not trouves:
            continue
        couverture = sum(poids[s] for _, s in trouves) / total
        densite = sum(d["count"][s] for _, s in trouves) / (sum(d["count"].values()) + 50)
        res.append({"doc_id": doc_id, "titre": rag.short_title(d["title"]), "texte": " ".join(d["texts"]),
                    "trouves": [t for t, _ in trouves], "manquants": [t for t, s in ings if not d["count"].get(s)],
                    "couverture": couverture, "densite": densite})
    res.sort(key=lambda r: (-r["couverture"], -len(r["trouves"]), -r["densite"]))
    # on ne propose pas une recette qui couvre nettement moins que la meilleure (moins de 60 % de sa couverture)
    return [r for r in res if r["couverture"] >= 0.6 * res[0]["couverture"]][:k]


def _liste(mots):
    return ", ".join(mots)


def _liste_recettes(recettes):
    """Liste des recettes, construite par le code : titres, ingrédients utilisés / non utilisés sont des faits calculés,
    pas du texte généré (le petit modèle se trompait sur ces points)."""
    lignes = ["Voici les recettes du livre de cuisine qui utilisent le mieux tes ingrédients :"]
    for n, r in enumerate(recettes, 1):
        ligne = f"{n}. {r['titre']} [{n}] : utilise {_liste(r['trouves'])}."
        if r["manquants"]:
            ligne += f" Elle n'utilise pas : {_liste(r['manquants'])}."
        lignes.append(ligne)
    return "\n".join(lignes)


def _nettoyer_conseil(texte):
    """Le petit modèle déborde (plusieurs recettes, phrases répétées) : on garde 2 phrases distinctes au plus.
    Un titre seul sur sa ligne est recollé à la phrase qui suit."""
    morceaux = [m.strip() for m in re.split(r"(?<=[.!?])\s+|\n+", texte or "") if m.strip()]
    gardes = list(dict.fromkeys(morceaux))[:2]
    if len(gardes) == 2 and gardes[0][-1] not in ".!?:":
        gardes[0] += " :"
    return " ".join(gardes)


def _deleguer(question, state=None):
    niveau2 = importlib.import_module("src.level2")
    out = dict(niveau2.answer(question, state) if state else niveau2.answer(question))
    out["steps"] = [{"niveau3": "question déléguée au niveau 2"}] + list(out.get("steps") or [])
    return out


def answer(question: str, state: dict = None) -> dict:
    t0 = time.time()
    if not est_restes(question):
        return _deleguer(question, state)

    ings = ingredients(question)
    recettes = classer(ings)
    contexte = "\n".join(
        f"- {r['titre']} : utilise {_liste(r['trouves'])} ; n'utilise pas {_liste(r['manquants']) or 'rien'}. "
        f"Extrait : {r['texte'][:DOC_CHARS]}"
        for r in recettes
    )
    conseil, tin, tout, erreur = "", 0, 0, None
    try:
        r = llm.chat([
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Ingrédients de l'utilisateur : {_liste(t for t, _ in ings)}\n\n"
                                        f"Recettes :\n{contexte}\n\nDemande : {question}"},
        ], max_tokens=120)
        tin, tout = r["tokens_in"], r["tokens_out"]
        texte_llm = _nettoyer_conseil(r["message"].get("content") or "")
        # le conseil n'est gardé que s'il nomme bien une des recettes proposées
        if any(rag.norm(x["titre"]) in rag.norm(texte_llm) for x in recettes):
            conseil = texte_llm
    except Exception as e:  # le classement reste valable sans le LLM
        erreur = str(e)[:200]
    texte = _liste_recettes(recettes) + (f"\n\nConseil du chef : {conseil}" if conseil else "")
    etape = {"niveau3": "suggestion à partir des restes", "ingredients": [s for _, s in ings],
             "recettes": [{"id": x["doc_id"], "couverture": round(x["couverture"], 2)} for x in recettes],
             "repli_sans_llm": not conseil}
    if erreur:
        etape["erreur_llm"] = erreur
    return {
        "answer": texte,
        "sources": [x["doc_id"] for x in recettes],
        "retrieved": [x["doc_id"] for x in recettes],
        "state": {},
        "steps": [etape],
        "tokens_in": tin,
        "tokens_out": tout,
        "latency": time.time() - t0,
    }
