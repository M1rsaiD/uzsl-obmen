"""sweep-1, -2, -3: когда считались тестовые числа; какие прогоны отбракованы и когда обучены. Только чтение."""
import csv
import datetime as dt
import json
import os
import re

from v_common import OM, TUR, EXP, PREREG, git, out


def mt(p):
    return dt.datetime.fromtimestamp(os.path.getmtime(p)).strftime("%Y-%m-%d %H:%M:%S")


out("== A. Время: заморозка, правило остановки, таблицы M13, выгрузка")
fr = OM / "runs" / "TURNIR_FREEZE"
out("TURNIR_FREEZE mtime", mt(fr), "| 1-я строка:", fr.read_text().split("\n")[0][:12])
out("коммит 64983fb:", git("show", "-s", "--format=%ci %s", "64983fb").strip()[:90])
out("блоб предрега в 64983fb:", git("ls-tree", "64983fb", "reports/TURNIR_prereg.md").split()[2][:7])
for log in ("turnir_e1_chain.log", "turnir_e2_chain.log"):
    for i, l in enumerate((OM / "runs" / log).read_text(encoding="utf-8").split("\n"), 1):
        if "правило остановки" in l:
            out(f"{log}:{i}", l[:150])
            break
out("stoprule.md mtime", mt(TUR / "stoprule.md"), "(перезаписан цепочкой; первый расчёт — строка журнала выше)")
for l in (TUR / "stoprule.md").read_text(encoding="utf-8").split("\n"):
    if re.search(r"99|Δ|затрав|SL-GCN", l):
        out("  stoprule.md:", l[:200])
for f in ("reports/M13_report.md", "reports/m13_tables.md", "reports/M13_report_auto.md"):
    t = (OM / f).read_text(encoding="utf-8")
    out(f, "mtime", mt(OM / f), "| строк с «− Sohn»:", sum("− Sohn" in l or "- Sohn" in l for l in t.split("\n")))
npz = sorted(TUR.joinpath("preds").rglob("*.npz"), key=os.path.getmtime)
before = [p for p in npz if mt(p) < mt(fr)]
out(f"preds/*.npz: {len(npz)}; самый ранний {mt(npz[0])}, самый поздний {mt(npz[-1])}; до заморозки: {len(before)}")
mjs = list(TUR.joinpath("preds").rglob("metrics.json"))
n_ts = sum(1 for p in mjs if "top1_stand" in p.read_text())
out(f"preds/**/metrics.json с top1_stand: {n_ts} из {len(mjs)}; до заморозки изменены: {sum(mt(p) < mt(fr) for p in mjs)}")
for i in (575, 576, 577, 578, 579, 580, 581, 582, 583, 584, 585, 586):
    l = PREREG[i - 1]
    if re.search(r"Правило|не открывают|Исключение|Тот же запрет|top-1 теста", l):
        out(f"8603d29:{i}", l.strip()[:170])

out("\n== B. Отбракованные прогоны (export_failed.tsv: до правки В3 и сейчас)")
start_g1 = None
for i, l in enumerate((OM / "runs" / "turnir_e1_chain.log").read_text(encoding="utf-8").split("\n"), 1):
    m = re.match(r"\[(2026-11-\d\d \d\d:\d\d:\d\d)\]", l)
    if m:
        start_g1 = m.group(1)
        out("turnir_e1_chain.log: первая строка со временем", f":{i}", l[:110])
        break
out("предрег 4dcd4bb:", git("show", "-s", "--format=%ci", "4dcd4bb").strip())
for tag, f in (("до правки", TUR / "_bak_dopusk_0512" / "export_failed.tsv"), ("сейчас", TUR / "export_failed.tsv")):
    rows = [r for r in csv.reader(open(f, encoding="utf-8"), delimiter="\t")]
    uz = [r for r in rows if r[0] == "UzSL"]
    out(f"{tag}: строк {len(rows)}, корпус {len(uz)}")
    for r in uz:
        d = r[2]
        mj = os.path.join(d, "metrics.json")
        info = ""
        if os.path.isfile(mj):
            m = json.loads(open(mj).read())
            cm = m.get("git_commit") or m.get("code") or m.get("git_osnovnaya_model") or "?"
            cm = cm if isinstance(cm, str) else json.dumps(cm)[:40]
            info = f"commit {cm[:10]} | metrics.json {mt(mj)}"
        loc = "runs/TURNIR/train" if "/runs/TURNIR/train/" in d else "ВНЕ раннера турнира"
        out(f"  {r[1]:10s} {loc:22s} {d.split('/runs/')[-1]} | {info}")

out("\n== C. manifest 0114: прогоны, обученные до предрега турнира (коммит обучения раньше 4dcd4bb 05.11)")
pre = git("show", "-s", "--format=%ct", "4dcd4bb").strip()
cache = {}
rows = list(csv.DictReader(open(EXP / "manifest.csv", encoding="utf-8")))
by = {}
for r in rows:
    c = r["commit_train"]
    if not c:
        continue
    if c not in cache:
        try:
            cache[c] = git("show", "-s", "--format=%ct", c).strip()
        except Exception:
            cache[c] = None
    old = cache[c] is not None and int(cache[c]) < int(pre)
    k = (r["dataset"], r["model"], r["recipe"], r["condition"])
    by.setdefault(k, [0, 0])
    by[k][0 if old else 1] += 1
for k in sorted(by):
    if by[k][0]:
        out(f"  {k}: обучено до предрега {by[k][0]}, после {by[k][1]}")
out("  коммиты без даты:", [c for c, v in cache.items() if v is None])

out("\n== D. Код допуска: какие прогоны проходят сверку воспроизводимости (turnir_eval.export_cell)")
src = (OM / "scripts" / "turnir_eval.py").read_text(encoding="utf-8").split("\n")
for i in range(302, 372):
    l = src[i]
    if re.search(r"kind = |if kind|elif kind|data_ok\(d\)|m10_cache.one|AssertionError", l):
        out(f"turnir_eval.py:{i + 1}", l.strip()[:150])
for i, l in enumerate((OM / "scripts" / "m10_cache.py").read_text(encoding="utf-8").split("\n"), 1):
    if re.search(r"def within_tol|return abs\(round|assert within_tol|within_tol\(", l):
        out(f"m10_cache.py:{i}", l.strip()[:150])
