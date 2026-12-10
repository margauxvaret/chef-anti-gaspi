import json, statistics as stat
from pathlib import Path
def lire(p):
    rs = [json.loads(l) for l in open(p, encoding="utf-8") if l.startswith("{")]
    agg = lambda k: round(stat.fmean(r["score"].get(k, 0) for r in rs if isinstance(r.get("score"), dict)), 2)
    return {"cas": len(rs), "Recall@5": agg("hit5"), "MRR": agg("mrr"),
            "Exactitude": agg("correct"), "Source citee": agg("source_cited"),
            "Abstention": agg("abstained"),
            "Latence": round(stat.fmean(r.get("latency", 0) for r in rs), 1),
            "Tokens": int(stat.fmean((r.get("tokens_in", 0) + r.get("tokens_out", 0)) for r in rs))}
cols = ["cas","Recall@5","MRR","Exactitude","Source citee","Abstention","Tokens","Latence"]
print("\n| Variante | " + " | ".join(cols) + " |")
print("|---|" + "|".join(["---"]*len(cols)) + "|")
for nom, p in [("bm25","runs/variantes/rag_bm25.jsonl"),
               ("dense","runs/variantes/rag_dense.jsonl"),
               ("hybrid","runs/variantes/rag_hybrid.jsonl")]:
    if Path(p).exists():
        d = lire(p); print(f"| {nom} | " + " | ".join(str(d[c]) for c in cols) + " |")