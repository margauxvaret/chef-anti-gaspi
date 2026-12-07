"""Reconstruit runs/results.md a partir du dernier fichier runs/*_niveauN.jsonl de chaque niveau,
sans relancer le moindre test. Usage : python scripts/rebuild_table.py"""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import eval as ev  # noqa: E402

ESSAIS = {0: 1, 1: 1, 2: 3, 3: 3}  # essais par tache multi-etapes utilises pour chaque niveau
niveaux = sorted({int(p.split("niveau")[-1].split(".")[0]) for p in glob.glob("runs/*_niveau*.jsonl")})
results = {}
for lv in niveaux:
    fichier = sorted(glob.glob(f"runs/*_niveau{lv}.jsonl"))[-1]
    rows = [json.loads(l) for l in open(fichier, encoding="utf-8") if l.strip()]
    results[lv] = ev.aggregate(rows, ESSAIS.get(lv, 1))
    print(f"niveau {lv} : {os.path.basename(fichier)} ({len(rows)} lignes)")
table = ev.table_md(results, 3)
with open("runs/results.md", "w", encoding="utf-8") as out:
    out.write(table + "\n")
print()
print(table)
