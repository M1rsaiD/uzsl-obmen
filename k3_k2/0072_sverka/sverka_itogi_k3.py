# к3 0072: сверка pairs.md (к2 0109) своим счётом по turnir_summary.csv — только агрегаты; бутстреп ДИ отсюда не повторить
import csv, re, sys
from itertools import groupby
from pathlib import Path
D = Path(sys.argv[1])
S = list(csv.DictReader(open(D / "turnir_summary.csv", encoding="utf-8")))
EQ = list(csv.DictReader(open(D / "turnir_summary_eq_k.csv", encoding="utf-8")))
key = lambda r: (r["dataset"], r["model"], r["kind"], r["members"], r["recipe"], r["condition"])
assert len({key(r) for r in S}) == len(S), "дубли строк"
def top(ds, model, recipe, cond, kind="single", n="1"):
    m = [r for r in S if key(r) == (ds, model, kind, n, recipe, cond)]
    assert len(m) == 1, (ds, model, recipe, cond, kind, n, len(m))
    return float(m[0]["top1"])
COND = {"Slovo": "scratch", "Bukva": "scratch", "UzSL": "transfer"}
REC = {"A1": "native", "A2": "native", "MPK_large": "native", "ST-GCN": "shared", "SL-GCN": "shared", "Sohn": "native"}
NAME = {"наша реализация Sohn": "Sohn", "наша реализация Sohn (родной)": ("Sohn", "native"), "наша реализация Sohn (общий)": ("Sohn", "shared"),
        "SL-GCN (общий)": ("SL-GCN", "shared")}
def side(s):
    s = s.strip(); v = NAME.get(s, s)
    return v if isinstance(v, tuple) else (v, REC[v])
num = lambda s: float(s.replace("−", "-").replace("+", ""))
# 1) все строки пар: Δ = разность одиночных; ↳ = предыдущая + 2.71; вывод по ДИ
rows, sec, prev, bad = [], "", None, []
for line in (D / "pairs.md").read_text(encoding="utf-8").splitlines():
    if line.startswith("#") or line.startswith("Корпус с нуля"):
        sec = line
    c = [x.strip() for x in line.strip("|").split("|")]
    if len(c) < 5 or not re.match(r"^[+\-−]\d", c[2]):
        continue
    ds, pair, d = c[0], c[1], num(c[2])
    lo, hi = [num(x) for x in re.findall(r"[+\-−]?\d+\.\d+", c[3])[:2]]
    verdict = c[5] if sec.startswith("## Э3") else c[4]
    want = "лучше" if lo > 0 else "хуже" if hi < 0 else "не установлено"
    if sec.startswith("## Э3"):
        want = {"лучше": "установлено (+)", "хуже": "установлено (−)", "не установлено": "не установлено"}[want]
    ok_v = verdict.startswith(want)
    if pair.startswith("↳"):
        dd = round(d - prev[0], 2); dl = round(lo - prev[1], 2); dh = round(hi - prev[2], 2)
        ok = dd == dl == dh == 2.71
        rows.append(f"{ds:5} {pair[:40]:40} Δ {d:+.2f}: сдвиг от строки выше {dd:+.2f}/{dl:+.2f}/{dh:+.2f} {'✓' if ok else '✗'}; вывод «{verdict[:14]}» по ДИ {'✓' if ok_v else '✗'}")
    else:
        if sec.startswith("## Э3"):
            calc = top(ds, "Sohn", "native", COND[ds], "ens_homo", "3") - top(ds, "Sohn", "native", COND[ds])
        else:
            a, b = [side(x) for x in pair.split(" − ")]
            cond = "scratch" if sec.startswith("Корпус с нуля") else COND[ds]
            calc = top(ds, a[0], a[1], cond) - top(ds, b[0], b[1], cond)
        ok = abs(calc - d) <= 0.006
        rows.append(f"{ds:5} {pair[:40]:40} Δ {d:+.2f}: разность одиночных {calc:+.3f} {'✓' if ok else '✗'}; вывод «{verdict[:14]}» по ДИ {'✓' if ok_v else '✗'}")
        prev = (d, lo, hi)
    if not (ok and ok_v):
        bad.append(rows[-1])
print("\n".join(rows)); print(f"строк пар проверено: {len(rows)}, расхождений: {len(bad)}")
# 2) толпа Sohn при «≡»: ens_mixed Sohn×N = ens_homo Sohn N (стенд 03715eb)
for r in S:
    if r["model"].startswith("Sohn×"):
        h = [x for x in S if key(x) == (r["dataset"], "Sohn", "ens_homo", r["members"], r["recipe"], r["condition"])]
        same = len(h) == 1 and (h[0]["top1"], h[0]["top1_lo"], h[0]["top1_hi"]) == (r["top1"], r["top1_lo"], r["top1_hi"])
        print(f"{r['dataset']:5} {r['model']} {r['kind']} {r['condition']}: = ens_homo Sohn {r['members']} — {'✓' if same else '✗'}")
# 3) N ≤ kmin в 7 ячейках: наибольший N ens_homo
for e in EQ:
    ns = [int(r["members"]) for r in S if (r["dataset"], r["model"], r["kind"], r["recipe"], r["condition"]) == (e["dataset"], e["model"], "ens_homo", e["recipe"], e["condition"])]
    main = top(e["dataset"], e["model"], e["recipe"], e["condition"])
    print(f"{e['model']:9} {e['recipe']:6} {e['condition']:8}: kmin {e['n_seeds']}, наибольший N ens_homo {max(ns) if ns else '—'} "
          f"{'✓' if (max(ns) if ns else 1) <= int(e['n_seeds']) else '✗'}; single {main:.3f} → равное k {float(e['top1']):.3f}, Δ {float(e['top1']) - main:+.3f}")
