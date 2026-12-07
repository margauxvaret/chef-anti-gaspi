"""Tests du niveau 3 (sans réseau ni modèle). Lancer : python -m unittest test_level3 -v"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TMP = tempfile.mkdtemp()
RECETTES = {
    "livre-de-cuisine-moussaka": ("Livre de cuisine/Moussaka", "Aubergines, tomates, viande hachée, oignon. Faire griller les aubergines puis monter la moussaka."),
    "livre-de-cuisine-ratatouille": ("Livre de cuisine/Ratatouille", "Aubergines, courgettes, tomates, poivrons, ail. Faire revenir les légumes."),
    "livre-de-cuisine-pip-rade": ("Livre de cuisine/Pipérade", "Poivrons, tomates, oignons, oeufs, piment d'Espelette. Cuire les poivrons doucement."),
    "livre-de-cuisine-hachis-parmentier": ("Livre de cuisine/Hachis parmentier", "Pommes de terre, boeuf haché, oignon, beurre. Écraser les pommes de terre."),
    "livre-de-cuisine-riz-au-lait": ("Livre de cuisine/Riz au lait", "Riz, lait, sucre, vanille. Cuire le riz dans le lait."),
    "livre-de-cuisine-crepes": ("Livre de cuisine/Crêpes", "Farine, oeufs, lait, beurre. La pâte doit être presque liquide, rien ne doit coller. Mélanger la farine et les oeufs."),
    "livre-de-cuisine-soupe": ("Livre de cuisine/Soupe de légumes", "Carottes, poireaux, pommes de terre, oignon, eau. Cuire les légumes."),
    "livre-de-cuisine-salade": ("Livre de cuisine/Salade de tomates", "Tomates, oignon, huile, vinaigre. Couper les tomates."),
    "livre-de-cuisine-intersection": ("Livre de cuisine/Intersection de recettes", "Aubergines, tomates, poivrons, oeufs, riz, pommes de terre, boeuf, lentilles, thon."),
}
for did, (titre, texte) in RECETTES.items():
    Path(_TMP, f"{did}.json").write_text(json.dumps({"id": did, "title": titre, "url": "", "text": texte}), encoding="utf-8")
os.environ.update(CORPUS_DIR=_TMP, RAG_MODE="bm25", LLM_MODEL="mock", EMBED_MODEL="mock")

from src import level3  # noqa: E402


def faux_llm(texte):
    return {"message": {"content": texte}, "tokens_in": 100, "tokens_out": 20, "latency": 0.1}


class Detection(unittest.TestCase):
    def test_demandes_de_restes(self):
        for q in ["J'ai des aubergines et des tomates, qu'est-ce que je peux cuisiner ?",
                  "Peux-tu me conseiller une recette avec des aubergines ?",
                  "Il me reste des poivrons et des œufs : une idée de recette ?",
                  "Que faire avec du riz ?"]:
            self.assertTrue(level3.est_restes(q), q)

    def test_le_reste_va_au_niveau_2(self):
        for q in ["Combien de temps faut-il cuire la moussaka ?",
                  "Prépare la liste de courses de la pipérade pour 4 personnes puis envoie-la.",
                  "J'ai déjà des pommes de terre et de l'oignon. Prépare ma liste de courses avec ce qui me manque.",
                  "Ajoute à ma liste de courses les poivrons de la pipérade.",
                  "Qu'est-ce que je peux faire à manger ?",
                  "Qu'est-ce que je peux faire avec ça ?",
                  "Il me reste presque rien dans le frigo, aide-moi.",
                  "Qui a gagné la Coupe du monde de football en 2018 ?"]:
            self.assertFalse(level3.est_restes(q), q)


class Classement(unittest.TestCase):
    def test_aubergines_et_tomates(self):
        rec = level3.classer(level3.ingredients("J'ai des aubergines et des tomates, que faire ?"))
        self.assertEqual({r["doc_id"] for r in rec[:2]}, {"livre-de-cuisine-moussaka", "livre-de-cuisine-ratatouille"})
        self.assertEqual(rec[0]["manquants"], [])

    def test_poivrons_et_oeufs(self):
        rec = level3.classer(level3.ingredients("Il me reste des poivrons et des œufs, une idée ?"))
        self.assertEqual(rec[0]["doc_id"], "livre-de-cuisine-pip-rade")

    def test_les_recettes_trop_partielles_sont_ecartees(self):
        rec = level3.classer(level3.ingredients("Il me reste des poivrons et des œufs, une idée ?"))
        self.assertEqual([r["doc_id"] for r in rec], ["livre-de-cuisine-pip-rade"])

    def test_pages_d_index_jamais_proposees(self):
        rec = level3.classer(level3.ingredients("J'ai des aubergines et des tomates, que faire ?"))
        self.assertNotIn("livre-de-cuisine-intersection", [r["doc_id"] for r in rec])

    def test_ingredient_manquant_signale(self):
        rec = level3.classer(level3.ingredients("J'ai des aubergines et du riz, que faire ?"))
        hauts = {r["doc_id"]: r for r in rec}
        self.assertIn("riz", hauts["livre-de-cuisine-moussaka"]["manquants"])


class Reponse(unittest.TestCase):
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

    def test_conseil_limite_a_deux_phrases_distinctes(self):
        debordement = ("Pan bagnat\nLe pan bagnat est simple. Le pan bagnat est simple.\n\n"
                       "Pizza au thon\nUne autre idée qui ne devrait pas apparaître.")
        self.assertEqual(level3._nettoyer_conseil(debordement), "Pan bagnat : Le pan bagnat est simple.")
        self.assertEqual(level3._nettoyer_conseil("Moussaka. Très bien. Et encore."), "Moussaka. Très bien.")
        self.assertEqual(level3._nettoyer_conseil(""), "")

    def test_delegation_au_niveau_2(self):
        faux = {"answer": "ok", "sources": [], "state": {"shopping_list": ["x"]}, "steps": [{"t": 1}], "tokens_in": 1,
                "tokens_out": 1, "latency": 0.5}
        fausse_level2 = mock.Mock(answer=mock.Mock(return_value=faux))
        with mock.patch.object(level3.importlib, "import_module", return_value=fausse_level2):
            out = level3.answer("Ajoute à ma liste de courses les poivrons de la pipérade.")
        fausse_level2.answer.assert_called_once()
        self.assertEqual(out["state"], {"shopping_list": ["x"]})
        self.assertEqual(out["steps"][1], {"t": 1})


if __name__ == "__main__":
    unittest.main()
