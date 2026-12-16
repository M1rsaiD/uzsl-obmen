"""turnir.json (к3) против runs/TURNIR/turnir_summary.csv: строки сводки. Только чтение."""
import csv, json
from v_common import OB, TUR, out
T = json.load(open(OB / "stat1/out/turnir.json", encoding="utf-8"))["summary"]
S = list(csv.DictReader(open(TUR / "turnir_summary.csv", encoding="utf-8")))
key = lambda r: (r["dataset"], r["model"], r["kind"], r["members"], r["recipe"], r["condition"])
cols = ["top1", "top1_lo", "top1_hi", "gflops", "params_m", "latency_ms", "n_seeds"]
s = {key(r): r for r in S}
bad = [(key(r), c) for r in T for c in cols if c in r and s.get(key(r), {}).get(c) != r[c]]
out(f"turnir.json: {len(T)} строк, сводка: {len(S)}; ключей совпало {sum(key(r) in s for r in T)}; расхождений по {cols}: {len(bad)}", bad[:5])
