"""sweep-5, -12 … -19 и sweep-ok: Э0, сверка порта, сводка, m11, предрег M13, текст статьи, цитаты к1. Только чтение."""
import csv
import json
import re

import numpy as np
from scipy import stats

from v_common import OM, OB, TUR, EXP, PREREG, git, out, vec, per_signer, order

out("== sweep-14: Э0 (log.csv pf1–pf5 против кривой ноутбука), эпохи 20–83")
ours = []
for k in range(1, 6):
    R = list(csv.DictReader(open(OM / f"runs/UzSohn/asl_e0/pf{k}/seed42/log.csv")))
    ours.append([100 * float(r["val_top1"]) for r in R])
ours = np.array(ours)
assert ours.shape == (5, 83), ours.shape
ref = json.load(open(OM / "reports/m13_sohn_ref_curve.json"))
rv = 100 * np.array(ref["val_categorical_accuracy"][:83])
mo = ours.mean(0)
e = np.arange(1, 84)
w = (e >= 20) & (e <= 83)
raw = (mo - rv)[w]
ma = lambda x: np.array([x[max(0, i - 4):i + 1].mean() for i in range(len(x))])  # 5 эпох назад
dma = (ma(mo) - ma(rv))[w]
chk = json.load(open(OM / "reports/m13_e0_check.json"))
out(f"среднее сырых разностей {raw.mean():.3f} (json {chk['mean_diff_pp']:.3f}); max|MA5| {np.abs(dma).max():.3f} "
    f"(json {chk['max_abs_diff_ma5_pp']:.3f}); max|сырых| {np.abs(raw).max():.3f}; ниже кривой (сырые) {int((raw < 0).sum())} из {w.sum()}; "
    f"MA5 ниже {int((dma < 0).sum())} из {w.sum()}")
out(f"эпоха 83: наша средняя {mo[82]:.2f}, ноутбук {rv[82]:.2f}, разность {mo[82] - rv[82]:+.2f}; passed={chk['passed']}; "
    f"SOHN_GAP в стенде: {re.search(r'SOHN_GAP = ([0-9.]+)', (OM / 'scripts/turnir_eval.py').read_text()).group(1)}")
P = (OM / "reports/M13_sohn_prereg.md").read_text(encoding="utf-8").split("\n")
for i in (16, 17, 19, 20, 27, 44, 45, 50, 78, 81, 88, 89):
    out(f"M13_sohn_prereg.md:{i}", P[i - 1][:230])
out("коммиты предрега M13:", " | ".join(git("log", "--format=%h %ci", "--", "reports/M13_sohn_prereg.md").split("\n")[:3]))

out("\n== sweep-17: сверка порта с TF (m13_port_check.json)")
pc = json.load(open(OM / "reports/m13_port_check.json"))
out("TF", pc["tf_version"], {k: (v["tf_total"], v["params_equal"], f"{v['max_abs_logit_diff_tf_vs_torch']:.2e}") for k, v in pc["models"].items()})

out("\n== sweep-18, -19: сводка турнира")
S = list(csv.DictReader(open(TUR / "turnir_summary.csv", encoding="utf-8")))
for r in S:
    if r["model"] == "Sohn" and r["kind"] == "single" and r["recipe"] == "native" and \
            (r["dataset"], r["condition"]) in (("UzSL", "transfer"), ("Slovo", "scratch"), ("UzSL", "scratch")):
        out(f"  {r['dataset']} {r['condition']} Sohn single: {r['top1']} [{r['top1_lo']}; {r['top1_hi']}] seeds {r['n_seeds']}")
out("  уровень ДИ сводки (bootstrap.json):", json.load(open(EXP / "bootstrap.json"))["tables"]["turnir_summary (top1_lo/hi, macro)"])
models = sorted({(r["dataset"], r["model"]) for r in S if r["kind"] == "single"})
out("  одиночки в сводке:", sorted({m for _, m in models}))
for m in ("E1", "BiLSTM", "transformer2L", "MLP", "M12_2n"):
    rr = [(r["dataset"], r["recipe"], r["condition"], r["n_seeds"]) for r in S if r["model"] == m and r["kind"] == "single"]
    out(f"  {m}: {rr}")
out("  предрег 8603d29:9:", PREREG[8][:200])

out("\n== sweep-5: рецепт SL-GCN/ST-GCN — П2 и валидация по фолдам (m11_tables.md)")
for i in (107, 108, 109, 110):
    out(f"  8603d29:{i}", PREREG[i - 1][:240])
M = (OM / "reports/m11_tables.md").read_text(encoding="utf-8").split("\n")
for i in (78, 102, 112, 148):
    v = [float(x) for x in re.findall(r"val (?:конец )?([0-9.]+)", M[i - 1])]
    out(f"  m11_tables.md:{i}: val по фолдам {v[:5]} → среднее {np.mean(v[:5]):.2f}" + (f"; Г3-2 {v[5:10]} → {np.mean(v[5:10]):.2f}" if len(v) >= 10 else ""))
out("  m11_tables.md:112:", M[111][:150])

out("\n== sweep-6: П5 и код вложенного LOSO")
out("  8603d29:118", PREREG[117][:260])
src = (OM / "scripts/turnir_eval.py").read_text(encoding="utf-8").split("\n")
for i in range(521, 545):
    if re.search(r"others|def correct_mixed_nested|LOSO|acc\[", src[i]):
        out(f"  turnir_eval.py:{i + 1}", src[i].strip()[:150])

out("\n== sweep-12: ничьи в файлах поправок после заморозки")
for p in (OM / "reports/TURNIR_posle_zamorozki.md", OB / "k2_k3/0112_v3/TURNIR_posle_zamorozki.md",
          OB / "k2_k1/0200_v3/TURNIR_posle_zamorozki.md"):
    t = p.read_text(encoding="utf-8")
    out(f"  {p.relative_to(p.parents[2])}: строк {t.count(chr(10))}, «ничь|tie|ties»: {len(re.findall(r'ничь|\\btie', t, re.I))}")
out("  git log этого файла:", git("log", "--format=%h %cs", "--", "reports/TURNIR_posle_zamorozki.md").replace("\n", " | "))
lessons = (OM / "reports/ERRORS_LESSONS.md").read_text(encoding="utf-8")
out("  ERRORS_LESSONS.md: «ничь»", len(re.findall("ничь", lessons)), "| коммит:", git("log", "-1", "--format=%h %cs %s", "--", "reports/ERRORS_LESSONS.md")[:90])

out("\n== sweep-8: t-ДИ строки Э3 (99 %, t₉ / t₁₈₇)")
for ds in ("Slovo", "UzSL"):
    a, b = vec(ds, "Sohn", "ens_homo", 3), vec(ds, "Sohn")
    od = order(ds)
    na, den = per_signer(a[1], a[2], od)
    nb, _ = per_signer(b[1], b[2], od)
    d = 100 * (na - nb) / den
    h = stats.t.ppf(0.995, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    out(f"  {ds}: Δ {d.mean():+.2f}, t-ДИ [{d.mean() - h:+.2f}; {d.mean() + h:+.2f}], n {len(d)}")

out("\n== Цитаты к1 в 8603d29")
for pat in (r"Замена основной модели", r"замена основной модели — по паре", r"Не принято ничего", r"m = 8 не меняется",
            r"^\- \*\*Название\*\*", r"ничего не принял или ветку закрыло"):
    for i, l in enumerate(PREREG, 1):
        if re.search(pat, l):
            out(f"  8603d29:{i}", l.strip()[:200])
out("  П21 начинается на строке", next(i for i, l in enumerate(PREREG, 1) if l.startswith("**П21.")),
    "; П22 —", next(i for i, l in enumerate(PREREG, 1) if l.startswith("**П22.")))

out("\n== Текст статьи: места, о которых пункты sweep (EN, RU; src)")
PAT = [r"before any test result", r"before its test results were computed", r"до того, как был посчитан",
       r"заморожен\w* до .{0,40}тестов", r"three models compared", r"each of three models", r"трёх моделей",
       r"eight reference rows", r"восьми справочных", r"Both corrections are documented", r"Обе правки описаны",
       r"no longer available", r"for every head size", r"within ±1\.5", r"late dropout of 0\.8 and a mean",
       r"never on test data", r"chosen without test data", r"better one on validation", r"every comparison with",
       r"Averaging five seeds", r"Six models take part", r"Runs trained before the tournament",
       r"predicted class indices and correctness", r"resampled to 30", r"38\.2% \[30\.8", r"less accurate on Slovo and on the corpus",
       r"loses 6 points"]
for lang in ("en", "ru"):
    for f in sorted((OB / "stat1/src" / lang).glob("*.md")):
        for i, l in enumerate(f.read_text(encoding="utf-8").split("\n"), 1):
            for p in PAT:
                for m in re.finditer(p, l):
                    out(f"  {lang}/{f.name}:{i}: …{l[max(0, m.start() - 60):m.end() + 60]}…")

out("\n== доп.: среднее разностей сглаженных (MA5) кривых, эпохи 20–83")
out(f"  среднее MA5 {dma.mean():.3f}; среднее сырых {raw.mean():.3f}; min|сырых| {np.abs(raw).min():.3f}")
