# к3 0079: приёмка 0114 В — предсказания одиночных прогонов дают векторы А и manifest.
# Запуск: python3 -I preds_k3.py <k2_k3>
# Проверяет: correct = (pred1 == true); n и top1 manifest; rec есть в records 0001; классы в classes 0001;
# фолд УзЖЯ = signer records; single-векторы = среднее correct по затравкам записи (точно); eq_k = первые k затравок записи.
import csv, gzip, json, sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

K = Path(sys.argv[1]); EX = K / "0114_turnir_export"; E1 = K / "0001_article1_exports"
SP = {"Slovo": "slovo", "Bukva": "bukva", "UzSL": "uzsl"}
recs = {sp: {r["rec"]: r["signer"] for r in csv.DictReader(gzip.open(E1 / f"records/{sp}.csv.gz", "rt", encoding="utf-8"))} for sp in SP.values()}
ncls = {sp: len(json.load(open(E1 / f"classes/{sp}.json", encoding="utf-8"))) for sp in SP.values()}

man = list(csv.DictReader(open(EX / "manifest.csv", encoding="utf-8")))
runs = [m for m in man if m["preds_path"]]
bad = []; by = defaultdict(lambda: defaultdict(dict)); rows_total = 0
for m in runs:
    sp = SP[m["dataset"]]; n = c = 0
    for r in csv.DictReader(gzip.open(EX / m["preds_path"], "rt", encoding="utf-8")):
        n += 1; c += int(r["correct"])
        if int(r["correct"]) != (r["pred1"] == r["true"]): bad.append((m["preds_path"], r["rec"], "correct ≠ (pred1 = true)"))
        if r["rec"] not in recs[sp]: bad.append((m["preds_path"], r["rec"], "нет в records"))
        if not all(0 <= int(r[k]) < ncls[sp] for k in ("true", "pred1", "pred2", "pred3", "pred4", "pred5")): bad.append((m["preds_path"], r["rec"], "класс вне classes"))
        if sp == "uzsl" and m["fold"] != "other" and recs[sp][r["rec"]] != m["fold"]: bad.append((m["preds_path"], r["rec"], "фолд ≠ signer records"))
        by[(m["dataset"], m["model"], m["recipe"], m["condition"])][r["rec"]][int(m["seed"])] = int(r["correct"])
    rows_total += n
    if n != int(m["n"]) or abs(c / n - float(m["top1"])) > 1e-12: bad.append((m["preds_path"], "", f"n/top1 manifest: {n} {c / n} vs {m['n']} {m['top1']}"))
print(f"прогонов {len(runs)}, строк {rows_total}, отбракованных строк manifest {len(man) - len(runs)}; ошибок в предсказаниях {len(bad)}")
for b in bad[:10]: print("  ✗", b)

def vec(p):
    return {r["rec"]: (r["signer"], Fraction(r["value"]).limit_denominator(10)) for r in csv.DictReader(gzip.open(p, "rt", encoding="utf-8"))}

ok = miss = 0; vbad = []
for r in csv.DictReader(open(EX / "vectors/index.csv", encoding="utf-8")):
    if r["kind"] != "single": continue
    key = (r["dataset"], r["model"], r["recipe"], r["condition"])
    if key not in by: miss += 1; vbad.append((r["file"], "нет прогонов")); continue
    k = int(r["n_seeds"]) if r["table"] == "eq_k" else None
    v = vec(EX / r["file"]); P = by[key]
    if set(v) != set(P): vbad.append((r["file"], f"записи: векторов {len(v)}, предсказаний {len(P)}")); continue
    diff = 0
    for rec, (sig, val) in v.items():
        seeds = sorted(P[rec]); seeds = seeds[:k] if k else seeds
        if Fraction(sum(P[rec][s] for s in seeds), len(seeds)) != val: diff += 1
    if diff: vbad.append((r["file"], f"value не совпало у {diff} записей"))
    else: ok += 1
print(f"single-векторов: совпало {ok}, расхождений {len(vbad)}")
for b in vbad[:10]: print("  ✗", b)
