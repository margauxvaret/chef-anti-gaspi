"""Propose des cas de test « restes » verifies sur le corpus reel.

Pour chaque combinaison d'ingredients, liste les recettes dont le texte contient TOUS ces ingredients :
ce sont les recettes acceptables comme reponse. Ecrit les cas retenus (1 a 6 recettes acceptables) dans
tests_restes_candidats.jsonl. Usage : python scripts/proposer_cas_restes.py
"""
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = Path(os.getenv("CORPUS_DIR", ROOT / "data" / "corpus"))
MAX_CAS, MAX_ACCEPTABLES = 8, 10
# Pages d'index de Wikilivres (listes de recettes, pas des recettes) : ni acceptables ni proposees.
EXCLUS_TITRES = ("intersection de recettes", "cuisine algerienne", "recettes grecque")

CANDIDATS = [
    ("J'ai des aubergines et des tomates, qu'est-ce que je peux cuisiner ?", ["aubergine", "tomate"]),
    ("Il me reste des poivrons et des œufs : tu as une idée de recette ?", ["poivron", "oeuf"]),
    ("Je dois finir des pommes de terre et du bœuf, que faire ?", ["pomme de terre", "boeuf"]),
    ("J'ai des pois chiches et des tomates, que puis-je préparer ?", ["pois chiche", "tomate"]),
    ("Il me reste du poulet et du riz, une idée de recette ?", ["poulet", "riz"]),
    ("J'ai du porc et du lait de coco, que faire avec ?", ["porc", "lait de coco"]),
    ("J'ai des haricots rouges et des oignons, qu'est-ce que je peux faire ?", ["haricot rouge", "oignon"]),
    ("Conseille-moi une recette avec des courgettes et des tomates.", ["courgette", "tomate"]),
    ("J'ai du thon et des œufs, qu'est-ce que je peux cuisiner ?", ["thon", "oeuf"]),
    ("Il me reste des nouilles et des cacahuètes, une idée ?", ["nouille", "cacahuete"]),
    ("J'ai des lentilles, qu'est-ce que je peux faire à manger avec ?", ["lentille"]),
    ("Il me reste des poireaux et des pommes de terre, que faire ?", ["poireau", "pomme de terre"]),
    ("Conseille-moi une recette avec des aubergines.", ["aubergine"], True),  # le cas qui a motivé le niveau 3
]


def norm(s):
    s = unicodedata.normalize("NFD", s.lower().replace("’", "'").replace("œ", "oe").replace("æ", "ae"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def motif(ingredient):
    """« pois chiche » reconnait aussi « pois chiches » ; chaque mot accepte un s ou x final."""
    mots = [m[:-1] if len(m) > 3 and m[-1] in "sx" else m for m in norm(ingredient).split()]
    return re.compile(r"\b" + r"\s+".join(re.escape(m) + "[sx]?" for m in mots) + r"\b")


docs = []
for p in sorted(CORPUS.glob("*.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    if any(x in norm(d["title"].split("/")[-1]) for x in EXCLUS_TITRES):
        continue
    docs.append({"id": d["id"], "titre": d["title"].split("/")[-1].split("(")[0].strip(), "texte": norm(d["title"] + "\n" + d["text"])})
if not docs:
    sys.exit(f"Aucun document dans {CORPUS}")

valides = []
for question, ings, *option in CANDIDATS:
    motifs = [motif(i) for i in ings]
    ok = [d for d in docs if all(m.search(d["texte"]) for m in motifs)]
    garde = 1 <= len(ok) <= MAX_ACCEPTABLES
    print(f"{'valide ' if garde else 'ecarte '} {len(ok):3d} recette(s) pour {' + '.join(ings)} : "
          + ", ".join(d["titre"] for d in ok[:8]) + (" ..." if len(ok) > 8 else ""))
    if garde:
        valides.append((not (option and option[0]), len(ok), question, ok))
valides.sort(key=lambda v: (v[0], v[1]))  # le cas forcé d'abord, puis les plus sélectifs
retenus = [{"id": f"rest-{i:02d}", "type": "restes", "question": q,
            "expected_titles": [d["titre"] for d in ok], "expected_sources": [d["id"] for d in ok]}
           for i, (_, _, q, ok) in enumerate(valides[:MAX_CAS], 1)]
print("\nCas retenus :")
for c in retenus:
    print(f"  {c['id']} ({len(c['expected_sources'])} recette(s) valable(s)) {c['question']}")

sortie = ROOT / "tests_restes_candidats.jsonl"
with open(sortie, "w", encoding="utf-8") as f:
    for c in retenus:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")
print(f"\n{len(retenus)} cas ecrits dans {sortie.name}. Verifie-les, puis ajoute-les a tests.jsonl.")
