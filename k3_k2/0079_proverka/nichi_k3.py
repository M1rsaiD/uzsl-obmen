# к3 0079: перекрёстная проверка к1 0178 п. 1.3 — упорядоченные пары одиночек в одном наборе и условии: сколько с ничьей, где float ≠ точно.
# Запуск: python3 -I nichi_k3.py <0114_turnir_export>
import csv, gzip, sys
from collections import defaultdict
from fractions import Fraction
from itertools import permutations
from pathlib import Path
import numpy as np
EX = Path(sys.argv[1]); groups = defaultdict(list)
for r in csv.DictReader(open(EX / "vectors/index.csv", encoding="utf-8")):
    if r["kind"] == "single": groups[(r["table"], r["dataset"], r["condition"])].append(r["file"])
def sums(f):
    vals = defaultdict(list)
    for r in csv.DictReader(gzip.open(EX / f, "rt", encoding="utf-8")):
        if r["signer"] != "other": vals[r["signer"]].append(r["value"])
    fl = {s: float(np.sum(np.array(v, dtype=np.float64))) for s, v in vals.items()}
    ex = {s: sum(Fraction(x).limit_denominator(10) for x in v) for s, v in vals.items()}
    return fl, ex
S = {}
tot = tie = diff = 0; maxd = 0
for g, fs in groups.items():
    for f in fs: S[f] = sums(f)
    for a, b in permutations(fs, 2):
        (fa, ea), (fb, eb) = S[a], S[b]
        tot += 1
        t = sum(1 for s in ea if ea[s] == eb[s])
        wf = sum(1 for s in fa if fa[s] - fb[s] < 0); we = sum(1 for s in ea if ea[s] - eb[s] < 0)
        tie += t > 0; diff += wf != we; maxd = max(maxd, abs(wf - we))
print({k: len(v) for k, v in groups.items()})
print(f"упорядоченных пар {tot}; с ничьей {tie}; float ≠ точно {diff}; наибольшая разница {maxd} исп.")
