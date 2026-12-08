import sys
from pathlib import Path
p = Path("src/level3.py"); s = p.read_text(encoding="utf-8")
if "def answer(question: str, state: dict = None)" in s:
    print("level3.py : deja a jour"); sys.exit(0)
s = s.replace("def answer(question: str) -> dict:",
              "def answer(question: str, state: dict = None) -> dict:")
a1 = "    if not est_restes(question):\n        return _deleguer(question)"
a2 = "    if not est_restes(question):\n        return _deleguer(question, state)"
assert a1 in s; s = s.replace(a1, a2)
b1 = 'def _deleguer(question):\n    out = dict(importlib.import_module("src.level2").answer(question))'
b2 = '''def _deleguer(question, state=None):
    niveau2 = importlib.import_module("src.level2")
    out = dict(niveau2.answer(question, state) if state else niveau2.answer(question))'''
assert b1 in s; s = s.replace(b1, b2)
p.write_text(s, encoding="utf-8")
print("level3.py : mis a jour")