"""sweep-4, -8, -9, -11: строки pairs.md / e3.md до и после правки В3; сдвиг +2,71 в S14. Только чтение."""
import csv
import re

from v_common import TUR, OB, out

NUM = r"[+-]?\d+\.\d+"


def rows(path):
    """(раздел, набор, пара) → dict(delta, lo, hi, verdict, micro_lo, micro_hi, share, raw)."""
    sec, res, prev = "", {}, ""
    for l in open(path, encoding="utf-8").read().split("\n"):
        if l.startswith("#"):
            sec = l.strip("# ").split("(")[0].strip()[:40]
            continue
        if l.endswith(":") and not l.startswith("|"):
            sec2 = l
            sec = sec.split(" / ")[0] + " / " + sec2
            continue
        if not l.startswith("| ") or l.startswith("| набор") or l.startswith("| пара") or "---" in l:
            continue
        c = [x.strip() for x in l.strip("|").split("|")]
        if c[1].startswith("↳"):
            c[1] = "↳ к строке: " + prev  # ключ строки устойчивости — по паре над ней
        else:
            prev = c[1]
        key = (sec, c[0], c[1])
        n = 2
        while key in res:
            key = (sec, c[0], c[1] + f" #{n}")
            n += 1
        d = dict(raw=c)
        try:
            d["delta"] = float(c[2])
            lo, hi = re.findall(NUM, c[3])
            d["lo"], d["hi"] = float(lo), float(hi)
            d["verdict"] = c[4]
            mm = re.findall(NUM, c[5]) if len(c) > 5 else []
            if len(mm) == 3:
                d["micro"], d["mlo"], d["mhi"] = map(float, mm)
            d["share"] = c[6] if len(c) > 6 else ""
        except (ValueError, IndexError):
            d["text"] = c[2]
        res[key] = d
    return res


def compare(name, a_path, b_path):
    a, b = rows(a_path), rows(b_path)
    out(f"== {name}: строк до {len(a)}, после {len(b)}; только до: {len(set(a) - set(b))}, только после: {len(set(b) - set(a))}")
    for k in sorted(set(a) - set(b)):
        out("   только ДО:", k, a[k].get("text", a[k].get("delta")))
    for k in sorted(set(b) - set(a)):
        out("   только ПОСЛЕ:", k, b[k].get("text", b[k].get("delta")))
    agg = {}
    for k in sorted(set(a) & set(b)):
        x, y = a[k], b[k]
        grp = "главные" if "главные" in k[0] else ("прочие" if "пары" not in k[0] else k[0][:25])
        if "↳" in k[2]:
            grp += " (↳)"
        if "delta" in x and "delta" in y:
            g = agg.setdefault(grp, dict(n=0, d=0, b=0, m=0, v=0))
            g["n"] += 1
            g["d"] = max(g["d"], abs(x["delta"] - y["delta"]))
            g["b"] = max(g["b"], abs(x["lo"] - y["lo"]), abs(x["hi"] - y["hi"]))
            if "mlo" in x and "mlo" in y:
                g["m"] = max(g["m"], abs(x["mlo"] - y["mlo"]), abs(x["mhi"] - y["mhi"]), abs(x["micro"] - y["micro"]))
            if x["verdict"] != y["verdict"]:
                g["v"] += 1
                out("   СМЕНА ВЫВОДА:", k, x["verdict"], "→", y["verdict"])
            if abs(x["delta"] - y["delta"]) > 0.1:
                out(f"   |ΔΔ| > 0,1: {k[1]} | {k[2][:70]} | {x['delta']:+.2f} [{x['lo']:+.2f}; {x['hi']:+.2f}] → "
                    f"{y['delta']:+.2f} [{y['lo']:+.2f}; {y['hi']:+.2f}]")
        elif x.get("text") != y.get("text"):
            out("   текст:", k, x.get("text", x.get("delta")), "→", y.get("text", y.get("delta")))
    for g, v in agg.items():
        out(f"   {g:30s} строк {v['n']:3d}: max|ΔΔ| {v['d']:.2f}, max|Δграниц| {v['b']:.2f}, max|Δ micro| {v['m']:.2f}, смен вывода {v['v']}")
    return a, b


pa, pb = compare("pairs.md", TUR / "_bak_dopusk_0512" / "pairs.md", TUR / "pairs.md")
ea, eb = compare("e3.md", TUR / "_bak_dopusk_0512" / "e3.md", TUR / "e3.md")
for tag, t in (("до", TUR / "_bak_dopusk_0512" / "e3.md"), ("после", TUR / "e3.md")):
    txt = open(t, encoding="utf-8").read()
    out(f"e3.md {tag}: «нет: затравок …» в однородных N = 5 на корпусе:",
        sum(1 for l in txt.split("\n") if l.startswith("| UzSL") and "×5" in l and "нет:" in l),
        "| строк «нет (П1)» в «Оба набора»:", txt.count("нет (П1)"))

out("\n== Сводка: строки ens_homo 5 корпуса (перенос) до и после")
for tag, t in (("до", TUR / "_bak_dopusk_0512" / "turnir_summary.csv"), ("после", TUR / "turnir_summary.csv")):
    R = list(csv.DictReader(open(t, encoding="utf-8")))
    s = sorted(f"{r['model']}/{r['recipe']}" for r in R if r["dataset"] == "UzSL" and r["kind"] == "ens_homo"
               and r["members"] == "5" and r["condition"] == "transfer")
    out(f"   {tag}: {len(R)} строк; ens_homo 5 UzSL transfer: {s}")

out("\n== Строки с портом с одной стороны: сдвиг +2,71 в pairs.md / e3.md и что в S14")
for k, v in list(pb.items()) + list(eb.items()):
    if "↳" in k[2] and ("Справочно" in k[0] or "смеш" in k[0].lower() or "толп" in k[0].lower() or "Смешанные" in k[0]):
        out(f"   {k[0][:28]} | {k[1]} | {k[2][:60]} | {v['delta']:+.2f} [{v['lo']:+.2f}; {v['hi']:+.2f}] {v['verdict']}")
for k, v in pb.items():
    if k[1] == "Bukva" and "Sohn" in k[2] and "↳" not in k[2] and "delta" in v:
        out(f"   pairs.md Bukva: {k[2]} | {v['delta']:+.2f} [{v['lo']:+.2f}; {v['hi']:+.2f}] | вывод: {v['verdict']}")
sup = (OB / "stat1" / "versions" / "v2.5_2026-12-16" / "latex" / "supp.tex").read_text(encoding="utf-8").split("\n")
for i, l in enumerate(sup, 1):
    if "Sohn" in l and "&" in l and ("Bukva" in l or "mixed" in l):
        out(f"   supp.tex:{i}", l.replace("$-$", "−")[:150])
out("   supp.tex: упоминаний 2.71 / shortfall:", sum(("2.71" in l or "shortfall" in l) for l in sup))

out("\n== Э3 «Sohn×3 − Sohn» (П25) и группа 3 «корпус с нуля» в pairs.md")
for k, v in pb.items():
    if "Sohn×3" in k[2] or ("с нуля" in k[0] or "Корпус с нуля" in k[0]):
        out("  ", k[0][:40], "|", " | ".join(v["raw"])[:220])
