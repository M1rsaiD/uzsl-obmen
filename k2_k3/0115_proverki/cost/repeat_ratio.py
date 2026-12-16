"""(е) Повторяемость задержки: turnir_cost.json (05.12 09:00) против turnir_cost_force.json (05.12 09:10), тот же код.

CUDA_VISIBLE_DEVICES= nice -n 19 <python 3.14.7> -I -B repeat_ratio.py > repeat_ratio.out
"""
import json
from pathlib import Path

R = Path.home() / "uzsign/osnovnaya_model/reports"
a, b = (json.loads((R / f).read_text()) for f in ("turnir_cost.json", "turnir_cost_force.json"))
rows = []
for ds, v in a.items():
    if not isinstance(v, dict):
        continue
    for m, r in v.items():
        x, y = r["latency_ms"], b[ds][m]["latency_ms"]
        assert r["gflops"] == b[ds][m]["gflops"] and r["T"] == b[ds][m]["T"]
        rows.append((max(x, y) / min(x, y), ds, m, r["T"], round(x, 3), round(y, 3)))
for k in sorted(rows, reverse=True):
    print(f"x{k[0]:.2f}  {k[1]:5s} {k[2]:14s} T={k[3]:<3} {k[4]:7.3f} -> {k[5]:7.3f}")
for thr in (5, 7, 9):
    lo = max(r[0] for r in rows if min(r[4], r[5]) < thr)
    hi = max(r[0] for r in rows if min(r[4], r[5]) >= thr)
    print(f"порог {thr} мс (по меньшему из двух): быстрее — до x{lo:.2f}, медленнее — до x{hi:.2f}")
