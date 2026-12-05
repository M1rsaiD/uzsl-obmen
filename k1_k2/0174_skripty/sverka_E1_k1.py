# к1 0174: сверка pairs.md (0197) с turnir_summary.csv — только по агрегатам из обмена.
# Δ macro пары = разность top1 одиночек (обе — macro по одним исполнителям); ↳ = сдвиг на 2,71; вывод = знак ДИ;
# Sohn×N (ens_mixed) = ens_homo Sohn N (03715eb). Запуск: python3 -I sverka_E1_k1.py <папка 0197_itogi>
import csv, re, sys
from pathlib import Path
D = Path(sys.argv[1])
S = {}
for r in csv.DictReader(open(D / "turnir_summary.csv", encoding="utf-8")):
    S[(r["dataset"], r["model"], r["kind"], r["members"], r["recipe"], r["condition"])] = r
MAIN = {"SL-GCN": "shared", "ST-GCN": "shared"}              # turnir_eval.py:49; к2 0080 (в), к1 0063
COND = {"Slovo": "scratch", "Bukva": "scratch", "UzSL": "transfer"}
num = lambda s: float(s.replace("−", "-").replace("+", ""))

def top1(ds, name, cond=None):
    m = re.fullmatch(r"(?:наша реализация )?(\S+?)(?: \((родной|общий)\))?", name.strip())
    model, rec = m.group(1), {"родной": "native", "общий": "shared", None: None}[m.group(2)]
    rec = rec or MAIN.get(model, "native")
    return float(S[(ds, model, "single", "1", rec, cond or COND[ds])]["top1"])

def verdict(lo, hi):
    return "лучше" if lo > 0 else "хуже" if hi < 0 else "не установлено"

ok = bad = 0; cond = None; last = None
for line in (D / "pairs.md").read_text(encoding="utf-8").splitlines():
    if line.startswith("Корпус с нуля"): cond = "scratch"
    c = [x.strip() for x in line.strip("|").split("|")]
    if len(c) < 5 or c[0] not in COND or "≡" in c[2] or not re.match(r"[+-]?\d", c[2]): continue
    ds, pair, d = c[0], c[1], num(c[2])
    lo, hi = map(num, re.findall(r"[+-]?\d+\.\d+", c[3])[:2])
    if pair.startswith("↳"):
        dd, (llo, lhi) = last
        good = abs(d - (dd + 2.71)) < 0.011 and abs(lo - (llo + 2.71)) < 0.011 and abs(hi - (lhi + 2.71)) < 0.011
        what = f"сдвиг +2,71 от {dd:+.2f}"
    elif "×" in pair:   # Э3: Sohn×3 − Sohn
        e = float(S[(ds, "Sohn×3", "ens_mixed", "3", "native", COND[ds])]["top1"]) - top1(ds, "Sohn")
        tlo, thi = map(num, re.findall(r"[+-]?\d+\.\d+", c[4])[:2])   # Э3: правило «оба» — перцентильный и t
        both = "лучше" if min(lo, tlo) > 0 else "хуже" if max(hi, thi) < 0 else "не установлено"
        good = abs(d - e) < 0.011 and {"лучше": "установлено (+)", "хуже": "установлено (−)"}.get(both, both) == c[5]
        what = f"Sohn×3 − Sohn по csv {e:+.2f}; «оба» по двум ДИ: {both}"
        print(f"{'ok ' if good else 'НЕТ'} {ds:5} {pair[:60]:60} Δ {d:+.2f} [{lo:+.2f}; {hi:+.2f}] t [{tlo:+.2f}; {thi:+.2f}] {c[5]} | {what}")
        ok += good; bad += not good; continue
    else:
        a, b = pair.split(" − ")
        e = top1(ds, a, cond) - top1(ds, b, cond)
        good = abs(d - e) < 0.011; what = f"разность одиночек {e:+.2f}"
    v = c[4].split(":")[0].replace("установлено (+)", "лучше")
    good &= v.startswith(verdict(lo, hi)) or (v == "не установлено" and verdict(lo, hi) == "не установлено")
    print(f"{'ok ' if good else 'НЕТ'} {ds:5} {pair[:60]:60} Δ {d:+.2f} [{lo:+.2f}; {hi:+.2f}] {c[4][:14]:14} | {what}")
    ok += good; bad += not good
    if not pair.startswith("↳"): last = (d, (lo, hi))

print(f"\nстрок пар: {ok + bad}, сошлось {ok}, не сошлось {bad}")
for ds in ("Slovo", "UzSL", "Bukva"):
    for N in ("3", "5"):
        mx, hm = S.get((ds, f"Sohn×{N}", "ens_mixed", N, "native", COND[ds])), S.get((ds, "Sohn", "ens_homo", N, "native", COND[ds]))
        if mx and hm:
            same = all(mx[k] == hm[k] for k in ("top1", "top1_lo", "top1_hi"))
            print(f"Sohn×{N} {ds}: ens_mixed = ens_homo по top1, lo, hi — {'да' if same else 'НЕТ'} ({mx['top1']})")
