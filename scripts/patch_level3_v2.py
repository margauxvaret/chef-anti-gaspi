"""Applique le correctif niveau 3 v2 (liste construite par le code, LLM = conseil court). Idempotent."""
import re, sys
from pathlib import Path

p = Path("src/level3.py")
s = p.read_text(encoding="utf-8")
if "_liste_recettes" in s:
    print("level3.py : déjà à jour"); sys.exit(0)

# 1. prompt
deb = s.index("SYSTEM = (")
fin = s.index("def stem(t):")
s = s[:deb] + '''SYSTEM = (
    "Tu es un chef anti-gaspi. On te donne les recettes déjà choisies pour l'utilisateur, avec ce qu'elles "
    "utilisent de ses ingrédients. Choisis-en UNE à cuisiner en premier : écris son nom exact, puis une phrase "
    "de justification fondée uniquement sur les ingrédients indiqués. Deux phrases maximum, en français, "
    "sans liste, sans numéro, sans rien inventer."
)


''' + s[fin:]

s = s.replace('DOC_CHARS = int(os.getenv("RESTES_DOC_CHARS", "1200"))', 'DOC_CHARS = int(os.getenv("RESTES_DOC_CHARS", "300"))')
s = s.replace("(défaut 1200)", "(défaut 300)")

# 2. réponse directe -> liste construite par le code
deb = s.index("def _reponse_directe(recettes):")
fin = s.index("def _deleguer(question):")
s = s[:deb] + '''def _liste_recettes(recettes):
    """Liste des recettes, construite par le code : titres, ingrédients utilisés / non utilisés sont des faits calculés,
    pas du texte généré (le petit modèle se trompait sur ces points)."""
    lignes = ["Voici les recettes du livre de cuisine qui utilisent le mieux tes ingrédients :"]
    for n, r in enumerate(recettes, 1):
        ligne = f"{n}. {r['titre']} [{n}] : utilise {_liste(r['trouves'])}."
        if r["manquants"]:
            ligne += f" Elle n'utilise pas : {_liste(r['manquants'])}."
        lignes.append(ligne)
    return "\\n".join(lignes)


''' + s[fin:]

# 3. answer()
deb = s.index("    ings = ingredients(question)\n    recettes = classer(ings)")
s = s[:deb] + '''    ings = ingredients(question)
    recettes = classer(ings)
    contexte = "\\n".join(
        f"- {r['titre']} : utilise {_liste(r['trouves'])} ; n'utilise pas {_liste(r['manquants']) or 'rien'}. "
        f"Extrait : {r['texte'][:DOC_CHARS]}"
        for r in recettes
    )
    conseil, tin, tout, erreur = "", 0, 0, None
    try:
        r = llm.chat([
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Ingrédients de l'utilisateur : {_liste(t for t, _ in ings)}\\n\\n"
                                        f"Recettes :\\n{contexte}\\n\\nDemande : {question}"},
        ], max_tokens=120)
        tin, tout = r["tokens_in"], r["tokens_out"]
        texte_llm = (r["message"].get("content") or "").strip()
        # le conseil n'est gardé que s'il nomme bien une des recettes proposées
        if any(rag.norm(x["titre"]) in rag.norm(texte_llm) for x in recettes):
            conseil = texte_llm
    except Exception as e:  # le classement reste valable sans le LLM
        erreur = str(e)[:200]
    texte = _liste_recettes(recettes) + (f"\\n\\nConseil du chef : {conseil}" if conseil else "")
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
'''
p.write_text(s, encoding="utf-8")
print("level3.py : mis à jour")

# tests
t = Path("test_level3.py")
ts = t.read_text(encoding="utf-8")
if "test_liste_construite_par_le_code" in ts:
    sys.exit(0)
deb = ts.index("class Reponse(unittest.TestCase):")
fin = ts.index("    def test_delegation_au_niveau_2(self):")
ts = ts[:deb] + '''class Reponse(unittest.TestCase):
    Q = "J'ai des aubergines et des tomates, qu'est-ce que je peux cuisiner ?"

    def test_liste_construite_par_le_code(self):
        txt = "Commence par la Moussaka : elle utilise vos aubergines et vos tomates."
        with mock.patch.object(level3.llm, "chat", return_value=faux_llm(txt)):
            out = level3.answer(self.Q)
        self.assertIn("Conseil du chef : " + txt, out["answer"])
        for n, r in enumerate(level3.classer(level3.ingredients(self.Q)), 1):
            self.assertIn(f"{n}. {r['titre']} [{n}]", out["answer"])
        self.assertEqual(out["tokens_in"], 100)
        self.assertFalse(out["steps"][0]["repli_sans_llm"])
        for cle in ("answer", "sources", "retrieved", "state", "steps", "tokens_in", "tokens_out", "latency"):
            self.assertIn(cle, out)

    def test_faits_exacts_meme_si_le_llm_se_trompe(self):
        faux = "La Pipérade n'utilise pas d'oeufs."  # affirmation fausse : la liste du code reste juste
        with mock.patch.object(level3.llm, "chat", return_value=faux_llm(faux)):
            out = level3.answer("Il me reste des poivrons et des œufs, une idée ?")
        ligne = [l for l in out["answer"].splitlines() if l.startswith("1.")][0]
        self.assertIn("Pipérade", ligne)
        self.assertIn("poivrons, oeufs", ligne)
        self.assertNotIn("n'utilise pas", ligne)

    def test_conseil_ecarte_si_aucune_recette_nommee(self):
        with mock.patch.object(level3.llm, "chat", return_value=faux_llm("Je ne trouve pas la réponse dans les documents.")):
            out = level3.answer(self.Q)
        self.assertTrue(out["steps"][0]["repli_sans_llm"])
        self.assertNotIn("Conseil du chef", out["answer"])
        self.assertTrue(out["answer"].startswith("Voici les recettes"))
        self.assertEqual(len(out["sources"]), len(level3.classer(level3.ingredients(self.Q))))

    def test_panne_du_llm(self):
        with mock.patch.object(level3.llm, "chat", side_effect=RuntimeError("HTTP 500")):
            out = level3.answer(self.Q)
        self.assertTrue(out["steps"][0]["repli_sans_llm"])
        self.assertIn("HTTP 500", out["steps"][0]["erreur_llm"])
        self.assertTrue(out["answer"].startswith("Voici les recettes"))

''' + ts[fin:]
t.write_text(ts, encoding="utf-8")
print("test_level3.py : mis à jour")