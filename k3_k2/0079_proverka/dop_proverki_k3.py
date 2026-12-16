# к3 0079: дополнительные проверки выгрузки 0114 (А): связь с records/ экспорта 0001, обезличивание, таблица равной стоимости e3.md.
# Запуск: python3 -I dop_proverki_k3.py <k2_k3>
import csv, gzip, re, sys
from collections import defaultdict
from pathlib import Path

K = Path(sys.argv[1]); EX = K / "0114_turnir_export"; REC = K / "0001_article1_exports/records"
SPACE = {"Slovo": "slovo", "Bukva": "bukva", "UzSL": "uzsl"}
recs = {sp: {r["rec"]: r for r in csv.DictReader(gzip.open(REC / f"{sp}.csv.gz", "rt", encoding="utf-8"))} for sp in SPACE.values()}

# 1. Каждая запись есть в records; у Slovo/Bukva signer совпадает; у корпуса signer records → S-код однозначно (функция).
bad, files, sig_pat = [], 0, set()
mapping = defaultdict(set)
for p in sorted((EX / "vectors").rglob("*.csv.gz")):
    ds = p.relative_to(EX / "vectors").parts[1]; R = recs[SPACE[ds]]; files += 1
    for r in csv.DictReader(gzip.open(p, "rt", encoding="utf-8")):
        if r["rec"] not in R: bad.append((str(p), r["rec"], "нет в records")); continue
        if ds != "UzSL":
            if r["signer"] != R[r["rec"]]["signer"]: bad.append((str(p), r["rec"], "signer ≠ records"))
            if not re.fullmatch(r"[0-9a-f]{32}", r["signer"]): sig_pat.add((ds, "не хеш"))
        else:
            mapping[R[r["rec"]]["signer"]].add(r["signer"])
            if not re.fullmatch(r"S\d\d|other", r["signer"]): sig_pat.add((ds, r["signer"]))
        if not 0 <= float(r["value"]) <= 1: bad.append((str(p), r["rec"], "value вне [0; 1]"))
        if "composition" in r and not re.fullmatch(r"[A-Za-z0-9_+×\-]+", r["composition"]): bad.append((str(p), r["rec"], "composition"))
print(f"файлов {files}; ошибок связи/значений {len(bad)}; необычных signer {sorted(sig_pat)}")
for b in bad[:10]: print("  ✗", b)
multi = {k: v for k, v in mapping.items() if len(v) != 1}
print(f"корпус: исполнителей records {len(mapping)}, с неоднозначным S-кодом {len(multi)}; S-кодов {len(set().union(*mapping.values()))}")

# 2. Таблица равной стоимости e3.md: правило README 0114, п. 3 — из turnir_summary.csv.
rows = list(csv.DictReader(open(K / "0112_v3/turnir_summary.csv", encoding="utf-8")))
E3 = {"A1", "A2", "MPK_large", "ST-GCN", "SL-GCN", "Sohn"}
MAIN = lambda m: "shared" if m in ("SL-GCN", "ST-GCN") else "native"
for ds, cond in (("Slovo", "scratch"), ("UzSL", "transfer")):
    cand = [r for r in rows if r["dataset"] == ds and r["condition"] == cond and int(r["members"]) <= 5
            and (r["kind"] == "ens_mixed" or (r["model"] in E3 and r["recipe"] == MAIN(r["model"])))]
    priced = [r for r in cand if re.fullmatch(r"[0-9.]+", r["gflops"])]
    for budget in (1, 5, 20):
        ok = [r for r in priced if float(r["gflops"]) <= budget]
        best = max(ok, key=lambda r: float(r["top1"]))  # max берёт первую при равных — как в README
        print(ds, budget, best["model"], best["kind"], best["members"], best["top1"], best["gflops"])
    print(ds, "без цены:", len(cand) - len(priced))
# сравнение: наша толпа при ≤ 20 GFLOPs против лучшей Sohn-строки (точечно)
for ds, cond in (("Slovo", "scratch"), ("UzSL", "transfer")):
    mix = [r for r in rows if r["dataset"] == ds and r["condition"] == cond and r["kind"] == "ens_mixed" and "Sohn" not in r["model"]]
    for r in mix: print(ds, "наша толпа", r["model"], r["members"], r["top1"], r["gflops"])
