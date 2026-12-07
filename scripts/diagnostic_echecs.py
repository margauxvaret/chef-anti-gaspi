import json, sys, unicodedata
sys.path.insert(0, ".")
from src import level1 as L

def norm(s):
    return "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")

attendus = {}
for ligne in open("tests.jsonl", encoding="utf-8"):
    if ligne.startswith("{"):
        c = json.loads(ligne)
        if c["id"] in ("doc-01", "doc-12", "doc-14", "doc-15"):
            attendus[c["id"]] = c

L.warmup()
for cid, c in attendus.items():
    mot = norm(c["expected_keywords"][0])
    ranked, _ = L.retrieve(c["question"])
    donnes = ranked[:L.TOP_K]
    ctx_donne = norm(L.build_context(donnes))
    ctx_tout = norm(L.build_context(ranked))
    print(cid, "| attendu :", mot)
    print("   dans les", len(donnes), "passages donnés au modèle :", mot in ctx_donne, "| dans les", len(ranked), "premiers :", mot in ctx_tout)
    print("   documents des passages donnés :", L.doc_ranking(donnes))
