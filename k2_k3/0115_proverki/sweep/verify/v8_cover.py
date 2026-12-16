"""4.4: «каждая — пять затравок, два рецепта, Slovo/Bukva SD-5 и корпус с нуля и с переносом» — покрытие сводки. Только чтение."""
import csv
from v_common import TUR, out
S = list(csv.DictReader(open(TUR / "turnir_summary.csv", encoding="utf-8")))
E = list(csv.DictReader(open(TUR / "turnir_summary_eq_k.csv", encoding="utf-8")))
cells = [("Slovo", "scratch"), ("Bukva", "scratch"), ("UzSL", "scratch"), ("UzSL", "transfer")]
for m in ("Sohn", "A1", "A2", "MPK_large", "SL-GCN", "ST-GCN"):
    for rec in ("native", "shared"):
        row = []
        for ds, c in cells:
            r = [x for x in S if (x["dataset"], x["model"], x["kind"], x["recipe"], x["condition"]) == (ds, m, "single", rec, c)]
            k = [x["n_seeds"] for x in E if (x["dataset"], x["model"], x["recipe"], x["condition"]) == (ds, m, rec, c)]
            row.append(f"{ds[:5]}/{c[:5]}: {r[0]['n_seeds'] if r else '—'}{'(kmin ' + k[0] + ')' if k else ''}")
        out(f"{m:10s} {rec:7s}", " | ".join(row))
