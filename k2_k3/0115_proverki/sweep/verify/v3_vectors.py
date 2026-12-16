"""sweep-7, -9, -10, табл. 10 и S14: пересчёт по векторам 0114 своим кодом (рецепт бутстрепа — bootstrap.json). Только чтение."""
import json

from v_common import OB, vec, pair, out

LO, P = "UzSL", "Slovo"
MAIN = {"Sohn": "native", "A1": "native", "A2": "native", "MPK_large": "native", "SL-GCN": "shared", "ST-GCN": "shared"}


def show(tag, r, ref=None):
    s = (f"{tag:55s} {r['delta']:+7.2f} [{r['lo']:+.2f}; {r['hi']:+.2f}]  хуже: стенд {r['worse_float']}/{r['n']}, "
         f"точно {r['worse_exact']}/{r['n']} (ничьих {r['ties']}, лучше {r['better_exact']})")
    if ref is not None:
        s += f" | turnir.json: {ref['delta']:+.2f} [{ref['ci'][0]:+.2f}; {ref['ci'][1]:+.2f}] хуже {ref['worse']}/{ref['n_signers']}"
    out(s)


T = json.load(open(OB / "stat1" / "out" / "turnir.json", encoding="utf-8"))

out("== Табл. 10: главные пары (99,875 %, B 20 000)")
for ds in (P, LO):
    for b in ("A1", "SL-GCN"):
        r = pair(vec(ds, "Sohn"), vec(ds, b), ds, level=1 - 0.01 / 8, B=20000)
        show(f"{ds}: Sohn − {b}", r, T["main"][f"{ds}: Sohn - {b}"])
        out(f"{'':55s} со сдвигом +2,71: {r['delta'] + 2.71:+.2f} [{r['lo'] + 2.71:+.2f}; {r['hi'] + 2.71:+.2f}]")

out("\n== sweep-7: перенос − с нуля, главный рецепт, 95 %, B 10 000, seed 20261104 — все шесть моделей корпуса")
lows, highs = [], []
for m, rec in MAIN.items():
    a, b = vec(LO, m, recipe=rec, cond="transfer"), vec(LO, m, recipe=rec, cond="scratch")
    r = pair(a, b, LO, level=0.95)
    key = f"UzSL: {m} transfer - scratch"
    show(f"{m} ({rec}) перенос − с нуля", r, T["reference"].get(key))
    lows.append(r["delta"])
out(f"   диапазон Δ: {min(lows):+.2f} … {max(lows):+.2f}")

out("\n== sweep-9: группа 3, рецепт авторов − общий у порта (95 %)")
for ds, cond in ((P, "scratch"), ("Bukva", "scratch"), (LO, "transfer"), (LO, "scratch")):
    r = pair(vec(ds, "Sohn", recipe="native", cond=cond), vec(ds, "Sohn", recipe="shared", cond=cond), ds, level=0.95)
    show(f"{ds} {cond}: Sohn авторов − общий", r)

out("\n== sweep-8: ×5 − ×1 и ×3 − ×1 у порта (95 % и 99 %)")
for ds in (P, LO):
    for N, lev, B in ((5, 0.95, None), (3, 0.99, 20000)):
        r = pair(vec(ds, "Sohn", "ens_homo", N), vec(ds, "Sohn"), ds, level=lev, B=B)
        show(f"{ds}: Sohn×{N} − Sohn ({lev:.0%}, B {B or 'BOOT'})", r, T["reference"].get(f"{ds}: Sohnx5 - Sohn") if N == 5 else None)

out("\n== sweep-10: «хуже» стенда (float) против точного счёта — все справочные строки S14 и pairs.md")
REF = [(ds, a, b) for ds in (P, LO, "Bukva") for a, b in (("A1", "SL-GCN"), ("A1", "ST-GCN"), ("A1", "A2"), ("A1", "MPK_large"))] + \
      [("Bukva", "Sohn", "A1"), ("Bukva", "Sohn", "SL-GCN")]
n_diff, n_pct = 0, 0
for ds, a, b in REF:
    r = pair(vec(ds, a), vec(ds, b), ds, level=0.95)
    key = f"{ds}: {a} - {b}"
    show(key, r, T["reference"].get(key))
    if r["worse_exact"] < r["worse_float"]:
        n_diff += 1
        n_pct += round(100 * r["worse_exact"] / r["n"]) != round(100 * r["worse_float"] / r["n"])
G3 = [(ds, ("Sohn", "native"), ("Sohn", "shared"), c) for ds, c in ((P, None), ("Bukva", None), (LO, None), (LO, "scratch"))] + \
     [(ds, ("Sohn", "shared"), ("SL-GCN", "shared"), None) for ds in (P, LO)]
for ds, (a, ra), (b, rb), c in G3:
    r = pair(vec(ds, a, recipe=ra, cond=c), vec(ds, b, recipe=rb, cond=c), ds, level=0.95)
    show(f"г3 {ds} {c or ''}: {a}({ra}) − {b}({rb})", r)
    if r["worse_exact"] < r["worse_float"]:
        n_diff += 1
        n_pct += round(100 * r["worse_exact"] / r["n"]) != round(100 * r["worse_float"] / r["n"])
for ds in (P, LO):  # строки S14, посчитанные к3 после турнира, и смешанные из e3.md
    for name, (a, b) in {"Sohn×5 − Sohn": (vec(ds, "Sohn", "ens_homo", 5), vec(ds, "Sohn")),
                         "Sohn×3 − Sohn": (vec(ds, "Sohn", "ens_homo", 3), vec(ds, "Sohn"))}.items():
        r = pair(a, b, ds, level=0.95)
        show(f"{ds}: {name}", r)
mixed = {P: "A2+MPK_large+ST-GCN+SL-GCN×2", LO: "MPK_large×2+ST-GCN+SL-GCN×2*"}
for ds, mm in mixed.items():
    r = pair(vec(ds, mm, "ens_mixed", 5, recipe="native"), vec(ds, "Sohn×5", "ens_mixed", 5, recipe="native"), ds, level=0.95)
    show(f"{ds}: смешанный×5 − Sohn×5", r, T["reference"].get(f"{ds}: mixed5 - Sohnx5"))
for m, rec in (("Sohn", "native"), ("A1", "native"), ("SL-GCN", "shared")):
    r = pair(vec(LO, m, recipe=rec, cond="transfer"), vec(LO, m, recipe=rec, cond="scratch"), LO, level=0.95)
    if r["worse_exact"] < r["worse_float"]:
        n_diff += 1
out(f"   ИТОГ: строк pairs.md (справочные + группа 3), где точный счёт меньше стендового: {n_diff}; "
    f"из них меняется печатный %: {n_pct}")

out("\n== Главные строки: стенд против точного счёта")
for ds in (P, LO):
    for b in ("A1", "SL-GCN"):
        r = pair(vec(ds, "Sohn"), vec(ds, b), ds, level=0.99875, B=20000)
        out(f"   {ds} Sohn − {b}: стенд {r['worse_float']}, точно {r['worse_exact']}, ничьих {r['ties']}")
