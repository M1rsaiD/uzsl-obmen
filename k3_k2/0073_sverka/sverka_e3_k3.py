# к3 0073: сверка e3.md (к2 0110) своим счётом по turnir_summary.csv (0109; числа после 7511b1e те же — к2 0110 п. 2)
import csv, re, sys
from pathlib import Path
S = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
E3 = Path(sys.argv[2]).read_text(encoding="utf-8").splitlines()
REC = {"A1": "native", "A2": "native", "MPK_large": "native", "ST-GCN": "shared", "SL-GCN": "shared", "Sohn": "native"}
COND = {"Slovo": "scratch", "UzSL": "transfer"}
def row(ds, model, kind, n, rec=None):
    m = [r for r in S if (r["dataset"], r["model"], r["kind"], r["members"], r["condition"]) == (ds, model, kind, str(n), COND[ds])
         and (rec is None or r["recipe"] == rec)]
    assert len(m) == 1, (ds, model, kind, n, len(m)); return m[0]
num = lambda s: float(s.replace("−", "-"))
res, prev, sec, oba, n_ok, bad = [], None, "", {}, 0, []
for line in E3:
    if line.startswith("#"): sec = line
    c = [x.strip() for x in line.strip("|").split("|")]
    if len(c) < 7 or c[0] not in COND: 
        if len(c) == 4 and c[0] not in ("пара", "---") and "Оба" in sec: oba[c[0]] = c[1:]
        continue
    ds, pair = c[0], c[1]
    if c[2].startswith("нет"):
        res.append(f"{ds} {pair}: «нет» (П1)"); continue
    d = num(c[2]); lo, hi = [num(x) for x in re.findall(r"[+\-]?\d+\.\d+", c[3])[:2]]; v = c[4]
    want = "лучше" if lo > 0 else "хуже" if hi < 0 else "не установлено"
    if pair.startswith("↳"):
        ok = round(d - prev[0], 2) == round(lo - prev[1], 2) == round(hi - prev[2], 2) == -2.71 and v == want
    else:
        m = re.match(r"(.+?)×(\d) − (.+?)×(\d)$", pair)
        if m:
            a, na, b, nb = m.groups()
            calc = float(row(ds, a, "ens_homo", na, REC[a])["top1"]) - float(row(ds, b, "ens_homo", nb, REC[b])["top1"])
        else:
            m = re.match(r"наша толпа N = (\d) \[(.+?);.*\] − Sohn×(\d)$", pair); N = m.group(1)
            comp = m.group(2)
            calc = float(row(ds, comp, "ens_mixed", N)["top1"]) - float(row(ds, f"Sohn×{N}", "ens_mixed", N)["top1"])
        # пары «X − Sohn» печатают sohn_verdict (П18): вывод сравниваю с ДИ по знаку, как и строку ↳
        ok = abs(calc - d) <= 0.006 and v.startswith(want)
        prev = (d, lo, hi)
    n_ok += ok
    if not ok: bad.append(line)
print(f"строк с числами: {n_ok + len(bad)}, сходится: {n_ok}, расхождений: {len(bad)}")
for b in bad: print("✗", b[:160])
print(f"строк «нет» (П1): {sum('«нет»' in x for x in res)}")
# «оба»: правило Э6 — одинаковый вывод на обоих наборах (не «не установлено»), иначе «не установлено»; «—» — пара на наборе не считалась
mis = [(k, v) for k, v in oba.items() if "—" in v[:2] and v[2] == "не установлено"]
print(f"строк «оба»: {len(oba)}; из них корпус «—» (не считан), а «оба» = «не установлено»: {len(mis)}")
# равная стоимость: свой отбор по тем же правилам e3_cost
for ds in COND:
    ok = []
    for r in S:
        if r["dataset"] != ds or r["condition"] != COND[ds] or int(r["members"]) > 5: continue
        if not (r["kind"] == "ens_mixed" or (r["model"] in REC and r["recipe"] == REC[r["model"]])): continue
        try: ok.append((float(r["gflops"]), float(r["top1"]), r["model"], r["kind"], r["members"]))
        except ValueError: pass
    for bud in (1, 5, 20):
        g, t, m, k, n = max((x for x in ok if x[0] <= bud), key=lambda x: x[1])
        best_non_sohn = max((x for x in ok if x[0] <= bud and not x[2].startswith("Sohn")), key=lambda x: x[1])
        print(f"{ds} ≤{bud}: {m} ({k}, N = {n}) {t:.2f} при {g:.3g}; лучшая не-Sohn: {best_non_sohn[2]} ({best_non_sohn[3]}, N = {best_non_sohn[4]}) {best_non_sohn[1]:.2f} при {best_non_sohn[0]:.3g}")
