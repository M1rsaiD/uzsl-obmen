# к1 0175: сверка e3.md (0198) с turnir_summary.csv (0197; числа те же, 7511b1e менял только source).
# Δ пары = разность top1 строк сводки (ens_homo N или ens_mixed); ↳ = +2,71 к Sohn, у Э3 Sohn — вычитаемое, значит Δ − 2,71; вывод = знак ДИ; «оба» (Э6);
# победители по бюджету — тем же правилом (наибольшая точечная top1 при GFLOPs ≤ бюджета).
# Запуск: python3 -I sverka_E3_k1.py <turnir_summary.csv> <e3.md>
import csv, re, sys
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
MAIN = {"SL-GCN": "shared", "ST-GCN": "shared"}; COND = {"Slovo": "scratch", "UzSL": "transfer"}
E3 = ("A1", "A2", "MPK_large", "ST-GCN", "SL-GCN", "Sohn")
def row(ds, model, kind, N, rec=None):
    rec = rec or MAIN.get(model, "native")
    r = [x for x in rows if (x["dataset"], x["model"], x["kind"], x["members"], x["condition"]) == (ds, model, kind, str(N), COND[ds])
         and (kind == "ens_mixed" or x["recipe"] == rec)]
    assert len(r) == 1, (ds, model, kind, N, len(r)); return float(r[0]["top1"])
num = lambda s: float(s.replace("−", "-"))
verdict = lambda lo, hi: "лучше" if lo > 0 else "хуже" if hi < 0 else "не установлено"
ok = bad = 0; last = None; sec = None
for line in open(sys.argv[2], encoding="utf-8").read().splitlines():
    if line.startswith("## "): sec = line
    c = [x.strip() for x in line.strip("|").split("|")]
    if len(c) < 5 or c[0] not in COND or not re.match(r"[+-]\d", c[2]): continue
    ds, pair, d = c[0], c[1], num(c[2]); lo, hi = map(num, re.findall(r"[+-]?\d+\.\d+", c[3])[:2])
    if pair.startswith("↳"):
        e = last - 2.71; what = "+2,71 к Sohn (сторона b) → Δ − 2,71"
    elif pair.startswith("наша толпа"):
        N = int(re.search(r"N = (\d)", pair).group(1))
        mix = [float(x["top1"]) for x in rows if x["dataset"] == ds and x["kind"] == "ens_mixed" and x["members"] == str(N)
               and x["condition"] == COND[ds] and not x["model"].startswith("Sohn")]
        assert len(mix) == 1, mix; e = mix[0] - row(ds, f"Sohn×{N}", "ens_mixed", N); what = f"ens_mixed толпа − Sohn×{N}"
    else:
        (a, N), (b, _) = [re.fullmatch(r"(.+)×(\d)", s).groups() for s in pair.split(" − ")]
        e = row(ds, a, "ens_homo", N) - row(ds, b, "ens_homo", N); what = f"ens_homo N = {N}"
    good = abs(d - e) < 0.011 and c[4] == verdict(lo, hi)
    ok += good; bad += not good
    if not good: print(f"НЕТ {ds} {pair}: таблица {d:+.2f} {c[4]}, сводка {e:+.2f} {verdict(lo, hi)} ({what})")
    if not pair.startswith("↳"): last = d
print(f"строк пар: {ok + bad}, сошлось {ok}, не сошлось {bad}")
# победители по бюджету
for ds in COND:
    cand = [(float(r["gflops"]), float(r["top1"]), r) for r in rows if r["dataset"] == ds and r["condition"] == COND[ds]
            and int(r["members"]) <= 5 and (r["kind"] == "ens_mixed" or (r["model"] in E3 and r["recipe"] == MAIN.get(r["model"], "native")))
            and re.fullmatch(r"[\d.]+", r["gflops"])]
    for bud in (1, 5, 20):
        g, t, r = max([x for x in cand if x[0] <= bud], key=lambda x: x[1])
        rest = sorted([x for x in cand if x[0] <= bud and x[2] is not r], key=lambda x: -x[1])[0]
        print(f"{ds} ≤ {bud}: {r['model']} {r['kind']} N = {r['members']} {t:.2f} ({g:.3g} GFLOPs); второе место {rest[2]['model']} {rest[2]['kind']} N = {rest[2]['members']} {rest[1]:.2f}")
# лучшая строка без Sohn при том же бюджете — насколько «победа» точечная
for ds in COND:
    cand = [(float(r["gflops"]), float(r["top1"]), r) for r in rows if r["dataset"] == ds and r["condition"] == COND[ds]
            and int(r["members"]) <= 5 and not r["model"].startswith("Sohn")
            and (r["kind"] == "ens_mixed" or (r["model"] in E3 and r["recipe"] == MAIN.get(r["model"], "native")))
            and re.fullmatch(r"[\d.]+", r["gflops"])]
    for bud in (1, 5, 20):
        g, t, r = max([x for x in cand if x[0] <= bud], key=lambda x: x[1])
        print(f"{ds} ≤ {bud}: лучшая без Sohn — {r['model']} {r['kind']} N = {r['members']} {t:.2f} [{float(r['top1_lo']):.2f}; {float(r['top1_hi']):.2f}] ({g:.3g} GFLOPs)")
