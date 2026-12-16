"""Округление пограничных чисел 6.8 / S14 / предложенных замен: точные значения по векторам 0114 (свой счёт). Только чтение."""
import csv

from v_common import TUR, vec, pair, out

LO, P, B = "UzSL", "Slovo", "Bukva"
r = pair(vec(P, "A1"), vec(P, "SL-GCN"), P)
out(f"Slovo A1 − SL-GCN: {r['delta']:.4f} [{r['lo']:.4f}; {r['hi']:.4f}]  (текст: −3.0 [−4.9; −0.9])")
r = pair(vec(LO, "A1"), vec(LO, "SL-GCN"), LO)
out(f"корпус A1 − SL-GCN: {r['delta']:.4f} [{r['lo']:.4f}; {r['hi']:.4f}]  (текст: −2.6 [−4.5; −1.0])")
for b in ("A1", "SL-GCN"):
    r = pair(vec(P, "Sohn"), vec(P, b), P, level=0.99875, B=20000)
    out(f"Slovo Sohn − {b}: {r['delta']:.4f} [{r['lo']:.4f}; {r['hi']:.4f}]")
    r = pair(vec(LO, "Sohn"), vec(LO, b), LO, level=0.99875, B=20000)
    out(f"корпус Sohn − {b}: {r['delta']:.4f} [{r['lo']:.4f}; {r['hi']:.4f}]; +2.71: {r['delta'] + 2.71:.4f} [{r['lo'] + 2.71:.4f}; {r['hi'] + 2.71:.4f}]")
r = pair(vec(B, "Sohn"), vec(B, "A1"), B)
out(f"Bukva Sohn − A1: {r['delta']:.4f} [{r['lo']:.4f}; {r['hi']:.4f}]; +2.71: {r['delta'] + 2.71:.4f} [{r['lo'] + 2.71:.4f}; {r['hi'] + 2.71:.4f}]")
r = pair(vec(B, "Sohn"), vec(B, "SL-GCN"), B)
out(f"Bukva Sohn − SL-GCN: {r['delta']:.4f} [{r['lo']:.4f}; {r['hi']:.4f}]; +2.71: {r['delta'] + 2.71:.4f} [{r['lo'] + 2.71:.4f}; {r['hi'] + 2.71:.4f}]")
for ds, c in ((P, None), (B, None), (LO, None), (LO, "scratch")):
    r = pair(vec(ds, "Sohn", recipe="native", cond=c), vec(ds, "Sohn", recipe="shared", cond=c), ds)
    out(f"{ds} {c or ''} Sohn авторов − общий: {r['delta']:.4f} [{r['lo']:.4f}; {r['hi']:.4f}]")
for m, rec in (("A2", "native"), ("MPK_large", "native"), ("ST-GCN", "shared")):
    r = pair(vec(LO, m, recipe=rec, cond="transfer"), vec(LO, m, recipe=rec, cond="scratch"), LO)
    out(f"{m} перенос − с нуля: {r['delta']:.4f} [{r['lo']:.4f}; {r['hi']:.4f}]")
for ds, mm in ((P, "A2+MPK_large+ST-GCN+SL-GCN×2"), (LO, "MPK_large×2+ST-GCN+SL-GCN×2*")):
    r = pair(vec(ds, mm, "ens_mixed", 5, recipe="native"), vec(ds, "Sohn×5", "ens_mixed", 5, recipe="native"), ds)
    out(f"{ds} смешанный×5 − Sohn×5: {r['delta']:.4f} [{r['lo']:.4f}; {r['hi']:.4f}]; +2.71: {r['delta'] - 2.71:.4f} "
        f"[{r['lo'] - 2.71:.4f}; {r['hi'] - 2.71:.4f}]")
for ds in (P, LO):
    r = pair(vec(ds, "Sohn", "ens_homo", 3), vec(ds, "Sohn"), ds, level=0.99, B=20000)
    out(f"{ds} Sohn×3 − Sohn (99 %): {r['delta']:.4f} [{r['lo']:.4f}; {r['hi']:.4f}]")
S = list(csv.DictReader(open(TUR / "turnir_summary.csv", encoding="utf-8")))
best = {}
for r in S:
    if r["kind"] == "single" and r["dataset"] == B:
        best[(r["model"], r["recipe"])] = float(r["top1"])
out("Bukva одиночки (top-3):", sorted(best.items(), key=lambda kv: -kv[1])[:3])
for ds, cond in ((P, "scratch"), (LO, "transfer")):
    sing = sorted(((float(r["top1"]), r["model"], r["recipe"]) for r in S
                   if r["kind"] == "single" and r["dataset"] == ds and r["condition"] == cond), reverse=True)[:3]
    out(f"{ds} {cond} одиночки (top-3):", sing)
