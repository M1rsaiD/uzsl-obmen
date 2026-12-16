"""d (в записях) у 4 отбракованных: (acc, ref) из export_failed.tsv, n — из manifest 0114 (та же ячейка и фолд). Только чтение."""
import csv
from v_common import TUR, EXP, out
man = list(csv.DictReader(open(EXP / "manifest.csv", encoding="utf-8")))
for r in csv.reader(open(TUR / "export_failed.tsv", encoding="utf-8"), delimiter="\t"):
    if r[0] != "UzSL":
        continue
    parts = r[2].split("/runs/TURNIR/train/UzSL/")[1].split("/")  # модель/рецепт/условие/фолд/seedK
    acc, ref = map(float, r[3].strip("()").split(","))
    sc = [m for m in man if m["dataset"] == "UzSL" and m["model"] == parts[0] and m["recipe"] == parts[1]
          and m["condition"] == parts[2] and m["n"]]
    out_fold = parts[3]
    ns = {m["n"] for m in sc if m["fold"] == out_fold or m["fold"] == out_fold}
    # фолд в пути — внутреннее имя; n берём по S-коду через маску вывода: печатаем все n ячейки по фолдам
    n_by = {}
    for m in sc:
        n_by.setdefault(m["fold"], set()).add(m["n"])
    cand = [int(n) for f, s in n_by.items() for n in s if abs(acc * int(n) - round(acc * int(n))) < 1e-6 and abs(ref * int(n) - round(ref * int(n))) < 1e-6]
    for n in sorted(set(cand)):
        d = abs(round(acc * n) - round(ref * n))
        out(f"{parts[0]}/{parts[1]}/{parts[2]}/{parts[3]}/{parts[4]}: n={n}, d={d} записей, допуск {max(2, 0.005 * n):.2f}")
