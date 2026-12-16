# к3 0079: независимый пересчёт pairs.md и e3.md из векторов 0114 (А) и bootstrap.json (Б).
# Свой код к3: не импортирует стенд и скрипт к2. Запуск: python3 -I pereschet_k3.py <0114_turnir_export> <0112_v3>
# Суммы по исполнителям — точные (value · 2520 — целые) и numpy.sum float64 по строкам файла; печать сравнивается с официальной.
import csv, gzip, json, re, sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np
from scipy import stats

ROOT, OFF = Path(sys.argv[1]), Path(sys.argv[2])
BJ = json.load(open(ROOT / "bootstrap.json", encoding="utf-8"))
BOOT, BMAIN, ORDER = BJ["BOOT"], BJ["B_MAIN"], BJ["signer_order"]

_cache = {}
def vec(ds, model, kind, members, recipe, cond):
    key = (ds, model, kind, str(members), recipe, cond)
    if key in _cache: return _cache[key]
    p = ROOT / "vectors/summary" / ds / model / kind / str(members) / recipe / f"{cond}.csv.gz"
    rows = list(csv.DictReader(gzip.open(p, "rt", encoding="utf-8")))
    _cache[key] = rows
    return rows

def per_signer(rows, exact):
    vals, den = defaultdict(list), defaultdict(int)
    for r in rows:
        if r["signer"] == "other": continue
        vals[r["signer"]].append(r["value"]); den[r["signer"]] += 1
    if exact:
        fr = {v: Fraction(v).limit_denominator(10) for vs in vals.values() for v in vs}
        assert all(abs(float(f) - float(v)) < 1e-12 for v, f in fr.items())  # value = k/m, m ≤ 10
        num = {s: sum(fr[v] for v in vs) for s, vs in vals.items()}
    else:
        num = {s: float(np.sum(np.array(vs, dtype=np.float64))) for s, vs in vals.items()}
    return num, den

def pair(ds, a, b, level, B, exact=False):
    ra, rb = vec(*a), vec(*b)
    assert [r["rec"] for r in ra] == [r["rec"] for r in rb] and [r["signer"] for r in ra] == [r["signer"] for r in rb], (a, b)
    na, den = per_signer(ra, exact); nb, _ = per_signer(rb, exact)
    order = ORDER[ds]; assert sorted(order) == sorted(den), ds
    num = [na[s] - nb[s] for s in order]
    worse = sum(1 for x in num if x < 0)
    num = np.array([float(x) for x in num]); d = np.array([den[s] for s in order], dtype=float)
    ds_ = num / d
    idx = np.random.default_rng(BOOT[ds]["seed"]).integers(0, len(order), (B, len(order)))
    q = [(1 - level) / 2, (1 + level) / 2]
    mac = 100 * ds_.mean(); mlo, mhi = 100 * np.quantile(ds_[idx].mean(1), q)
    mic = 100 * num.sum() / d.sum(); clo, chi = 100 * np.quantile(num[idx].sum(1) / d[idx].sum(1), q)
    return dict(mac=mac, lo=mlo, hi=mhi, mic=mic, clo=clo, chi=chi, worse=worse, n=len(order), d=100 * ds_)

def verdict(lo, hi):
    return "лучше" if lo > 0 else "хуже" if hi < 0 else "не установлено"

f2 = lambda x: f"{x:+.2f}"
def cells(r):
    return [f2(r["mac"]), f"[{f2(r['lo'])}; {f2(r['hi'])}]", verdict(r["lo"], r["hi"]),
            f"{f2(r['mic'])} [{f2(r['clo'])}; {f2(r['chi'])}]", f"{100 * r['worse'] / r['n']:.0f} %"]

def parse(md):
    """Строки таблиц официального файла: (раздел, набор, пара) -> ячейки (по порядку появления)."""
    out, sec = [], ""
    for line in open(md, encoding="utf-8"):
        if line.startswith("#") or line.endswith(":\n") and not line.startswith("|"): sec = line.strip()
        if line.startswith("| ") and not line.startswith("| набор") and not line.startswith("| пара"):
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            out.append((sec, c))
    return out

SHARED = {"SL-GCN", "ST-GCN"}
rec = lambda m: "shared" if m in SHARED else "native"
COND = {"Slovo": "scratch", "Bukva": "scratch", "UzSL": "transfer"}
NAME = lambda s: "Sohn" if s.startswith("наша реализация Sohn") else s

def side(ds, s, kind="single", members=1, cond=None):
    m = re.match(r"(.+?) \((родной|общий)\)$", s)
    if m: model, r = NAME(m.group(1)), {"родной": "native", "общий": "shared"}[m.group(2)]
    else: model = NAME(s); r = rec(model)
    return (ds, model, kind, members, r, cond or COND[ds])

def check_pairs(exact):
    bad, n, worse_diff = [], 0, []
    for sec, c in parse(OFF / "pairs.md"):
        ds, name = c[0], c[1]
        if "≡" in c[2] or name.startswith("↳"): continue
        if "Э3" in sec:
            a = side(ds, "Sohn", "ens_homo", 3); b = side(ds, "Sohn")
            r = pair(ds, a, b, 0.99, BMAIN, exact)
            dd = r["d"]; h = stats.t.ppf(0.995, r["n"] - 1) * dd.std(ddof=1) / np.sqrt(r["n"])
            tlo, thi = dd.mean() - h, dd.mean() + h
            both = "установлено (+)" if r["lo"] > 0 and tlo > 0 else "установлено (−)" if r["hi"] < 0 and thi < 0 else "не установлено"
            got = [f2(r["mac"]), f"[{f2(r['lo'])}; {f2(r['hi'])}]", f"[{f2(tlo)}; {f2(thi)}]", both, f"{100 * r['worse'] / r['n']:.0f} %"]
        else:
            main = sec.startswith("# Э1")
            cond = "scratch" if "Корпус с нуля" in sec else None
            A, Bn = name.split(" − ")
            lev, B = (1 - 0.01 / 8, BMAIN) if main else (0.95, BOOT[ds]["B"])
            r = pair(ds, side(ds, A, cond=cond), side(ds, Bn, cond=cond), lev, B, exact)
            got = cells(r)
            if got[2] == "хуже" and c[4].startswith("хуже: ") and "с поправкой" in c[4]: got[2] = c[4]  # длинная формулировка; сдвиг проверяет robustness()
        n += 1
        if got != c[2:]:
            # доля «хуже» — отдельно (README 0114: ничьи d_s = 0)
            if got[:-1] == c[2:-1]: worse_diff.append((ds, name, c[-1], got[-1]))
            else: bad.append((ds, name, c[2:], got))
    return n, bad, worse_diff

def check_e3(exact):
    bad, n, worse_diff = [], 0, []
    for sec, c in parse(OFF / "e3.md"):
        if len(c) < 7 or c[1].startswith("↳") or c[2].startswith("нет") or c[0] not in BOOT: continue
        ds, name = c[0], c[1]
        A, Bn = name.split(" − ")
        def homo(s):
            m = re.match(r"(.+)×(\d)$", s); model = m.group(1)
            return side(ds, model, "ens_homo", int(m.group(2)))
        if A.startswith("наша толпа"):
            N = int(re.search(r"N = (\d)", A).group(1))
            comp = re.search(r"\[(.+?);", A).group(1)
            a = (ds, comp, "ens_mixed", N, "native", COND[ds]); b = (ds, f"Sohn×{N}", "ens_mixed", N, "native", COND[ds])
        else:
            a, b = homo(A), homo(Bn)
        r = pair(ds, a, b, 0.95, BOOT[ds]["B"], exact)
        got = cells(r); n += 1
        if got != c[2:]:
            if got[:-1] == c[2:-1]: worse_diff.append((ds, name, c[-1], got[-1]))
            else: bad.append((ds, name, c[2:], got))
    return n, bad, worse_diff

def robustness():
    """Строки «↳ устойчивость»: = строка выше ± 2,71 (Δ, lo, hi) и вывод по сдвинутому ДИ."""
    bad, n = [], 0
    for md in ("pairs.md", "e3.md"):
        prev = None
        for sec, c in parse(OFF / md):
            if c[1].startswith("↳") and prev:
                sgn = 1 if ("Sohn" in prev[1].split(" − ")[0]) else -1
                p = [float(x) for x in re.findall(r"[+-]\d+\.\d+", " ".join(prev[2:4]))[:3]]
                q = [float(x) for x in re.findall(r"[+-]\d+\.\d+", " ".join(c[2:4]))[:3]]
                ok = all(abs(qq - (pp + sgn * 2.71)) < 0.0101 for pp, qq in zip(p, q)) and verdict(q[1], q[2]) == c[4]
                n += 1
                if not ok: bad.append((md, prev[0], prev[1], c[2:5]))
            prev = c
    return n, bad

def equiv():
    """«≡»: Sohn×N (ens_mixed) = Sohn ens_homo N по каждой записи."""
    out = []
    for ds in BOOT:
        for N in (3, 5):
            for cond in ({"Slovo": ["scratch"], "Bukva": ["scratch"], "UzSL": ["transfer", "scratch"]}[ds]):
                x = vec(ds, f"Sohn×{N}", "ens_mixed", N, "native", cond); y = vec(ds, "Sohn", "ens_homo", N, "native", cond)
                out.append((ds, N, cond, [(r["rec"], r["value"]) for r in x] == [(r["rec"], r["value"]) for r in y]))
    return out

def nested_constant():
    """Вложенный LOSO: состав постоянен внутри исполнителя и зависит только от него."""
    res = []
    for p in sorted((ROOT / "vectors/summary/UzSL").glob("*/ens_mixed/*/native/*.csv.gz")):
        by = defaultdict(set)
        for r in csv.DictReader(gzip.open(p, "rt", encoding="utf-8")): by[r["signer"]].add(r.get("composition", ""))
        res.append((str(p.relative_to(ROOT)), all(len(v) == 1 for v in by.values()), len({next(iter(v)) for v in by.values()})))
    return res

if __name__ == "__main__":
    for exact in (False, True):
        tag = "точные суммы" if exact else "numpy.sum float64"
        for f in (check_pairs, check_e3):
            n, bad, wd = f(exact)
            print(f"{f.__name__} [{tag}]: строк {n}, расхождений по Δ/ДИ/выводу/micro {len(bad)}, по доле «хуже» {len(wd)}")
            for b in bad: print("  ✗", b)
            for w in wd: print("  ~ доля:", w)
    print("устойчивость (±2,71):", robustness())
    print("≡ Sohn×N = Sohn ens_homo N:", equiv())
    print("вложенный LOSO, состав постоянен у исполнителя:", nested_constant())
