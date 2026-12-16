"""Доп. к (е): изменения задержки между сеансами 05.12 09:00 и 09:10 — только для ячеек Таблицы 9 (Slovo, главный рецепт)
и Sohn корпуса; классификация порога 5 мс по официальному значению. Только чтение.
CUDA_VISIBLE_DEVICES= nice -n 19 <python 3.14.7> -I -B v_e2.py > v_e2.out
"""
import json
from pathlib import Path

R = Path.home() / "uzsign/osnovnaya_model/reports"
a, b = (json.loads((R / f).read_text()) for f in ("turnir_cost.json", "turnir_cost_force.json"))
T9 = ("Sohn", "A1", "A2", "MPK_large", "SL-GCN", "ST-GCN")  # одиночные главного рецепта в Табл. 9 (build.py spec)
for m in T9:
    x, y = a["Slovo"][m]["latency_ms"], b["Slovo"][m]["latency_ms"]
    print(f"Slovo {m:10s} {x:7.3f} -> {y:7.3f}  {100 * (y - x) / x:+6.1f} %")
x, y = a["UzSL"]["Sohn"]["latency_ms"], b["UzSL"]["Sohn"]["latency_ms"]
print(f"UzSL  Sohn       {x:7.3f} -> {y:7.3f}  {100 * (y - x) / x:+6.1f} %")
mx = max(abs(b["Slovo"][m]["latency_ms"] / a["Slovo"][m]["latency_ms"] - 1) for m in T9)
print(f"Табл. 9 (Slovo): макс. |изменение| {100 * mx:.1f} %")
# порог 5 мс по официальному значению (как читатель увидит в таблице), все 29 ячеек
rows = [(ds, m, r["latency_ms"], b[ds][m]["latency_ms"]) for ds, v in a.items() if isinstance(v, dict) for m, r in v.items()]
for lab, sel in (("офиц. ≥ 5 мс", lambda r: r[2] >= 5), ("офиц. < 5 мс", lambda r: r[2] < 5)):
    s = [r for r in rows if sel(r)]
    k = max(s, key=lambda r: max(r[2], r[3]) / min(r[2], r[3]))
    print(f"{lab}: n {len(s)}, макс. ×{max(k[2], k[3]) / min(k[2], k[3]):.3f} ({k[0]} {k[1]} {k[2]:.3f} -> {k[3]:.3f}, {100 * (k[3] - k[2]) / k[2]:+.1f} %)")
