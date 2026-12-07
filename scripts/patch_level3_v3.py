"""Niveau 3 v3 : le conseil du LLM est limité à 2 phrases distinctes. Idempotent."""
import sys
from pathlib import Path

p = Path("src/level3.py")
s = p.read_text(encoding="utf-8")
if "_nettoyer_conseil" in s:
    print("level3.py : déjà à jour"); sys.exit(0)

fonction = '''def _nettoyer_conseil(texte):
    """Le petit modèle déborde (plusieurs recettes, phrases répétées) : on garde 2 phrases distinctes au plus.
    Un titre seul sur sa ligne est recollé à la phrase qui suit."""
    morceaux = [m.strip() for m in re.split(r"(?<=[.!?])\\s+|\\n+", texte or "") if m.strip()]
    gardes = list(dict.fromkeys(morceaux))[:2]
    if len(gardes) == 2 and gardes[0][-1] not in ".!?:":
        gardes[0] += " :"
    return " ".join(gardes)


'''
s = s.replace("def _deleguer(question):", fonction + "def _deleguer(question):", 1)
ancien = 'texte_llm = (r["message"].get("content") or "").strip()'
assert ancien in s
s = s.replace(ancien, 'texte_llm = _nettoyer_conseil(r["message"].get("content") or "")')
p.write_text(s, encoding="utf-8")
print("level3.py : mis à jour")

t = Path("test_level3.py")
ts = t.read_text(encoding="utf-8")
test = '''    def test_conseil_limite_a_deux_phrases_distinctes(self):
        debordement = ("Pan bagnat\\nLe pan bagnat est simple. Le pan bagnat est simple.\\n\\n"
                       "Pizza au thon\\nUne autre idée qui ne devrait pas apparaître.")
        self.assertEqual(level3._nettoyer_conseil(debordement), "Pan bagnat : Le pan bagnat est simple.")
        self.assertEqual(level3._nettoyer_conseil("Moussaka. Très bien. Et encore."), "Moussaka. Très bien.")
        self.assertEqual(level3._nettoyer_conseil(""), "")

'''
marque = "    def test_delegation_au_niveau_2(self):"
if "test_conseil_limite_a_deux_phrases_distinctes" not in ts:
    ts = ts.replace(marque, test + marque, 1)
    t.write_text(ts, encoding="utf-8")
    print("test_level3.py : mis à jour")