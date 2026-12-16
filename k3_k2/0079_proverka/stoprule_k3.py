# к3 0079: stoprule.md из предсказаний 0114 В (README 0114: Sohn родной перенос затравки 42–46; SL-GCN общий перенос 0–2).
# Запуск: python3 -I stoprule_k3.py <0114_turnir_export>
import csv, gzip, json, sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np
EX = Path(sys.argv[1]); BJ = json.load(open(EX / "bootstrap.json", encoding="utf-8")); ORDER = BJ["signer_order"]["UzSL"]
def acc(model, recipe, seeds):
    per = defaultdict(list)
    for m in csv.DictReader(open(EX / "manifest.csv", encoding="utf-8")):
        if m["dataset"] == "UzSL" and m["model"] == model and m["recipe"] == recipe and m["condition"] == "transfer" and m["preds_path"] and int(m["seed"]) in seeds and m["fold"] != "other":
            for r in csv.DictReader(gzip.open(EX / m["preds_path"], "rt", encoding="utf-8")): per[(m["fold"], r["rec"])].append(int(r["correct"]))
    return {k: Fraction(sum(v), len(v)) for k, v in per.items()}
a = acc("Sohn", "native", range(42, 47)); b = acc("SL-GCN", "shared", range(0, 3))
assert set(a) == set(b)
num = defaultdict(Fraction); den = defaultdict(int)
for k in a: num[k[0]] += a[k] - b[k]; den[k[0]] += 1
n = np.array([float(num[s]) for s in ORDER]); d = np.array([den[s] for s in ORDER], float); ds = n / d
def ci(B, level, f):
    idx = np.random.default_rng(BJ["BOOT"]["UzSL"]["seed"]).integers(0, len(ORDER), (B, len(ORDER)))
    return 100 * np.quantile(f(idx), [(1 - level) / 2, (1 + level) / 2])
lo, hi = ci(BJ["B_MAIN"], 0.99, lambda i: ds[i].mean(1))
mlo, mhi = ci(BJ["BOOT"]["UzSL"]["B"], 0.95, lambda i: n[i].sum(1) / d[i].sum(1))
print(f"записей {len(a)}; Δ macro {100 * ds.mean():+.2f} [99 %: {lo:+.2f}; {hi:+.2f}]; +2,71 → {100 * ds.mean() + 2.71:+.2f} [{lo + 2.71:+.2f}; {hi + 2.71:+.2f}]; "
      f"micro {100 * n.sum() / d.sum():+.2f} [95 %: {mlo:+.2f}; {mhi:+.2f}]; хуже {sum(1 for s in ORDER if num[s] < 0)}/{len(ORDER)} (точно)")
