"""Независимая проверка (д) «≈ 30 условий» — только чтение, ЦП.

CUDA_VISIBLE_DEVICES= nice -n 19 <python 3.14.7> -I -B v_d.py > v_d.out
Печатает только числа, имена условий и коды фолдов Slovo (fold1–5); id записей и исполнителей не печатает.
"""
import csv
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

H = Path.home() / "uzsign"
OM = H / "osnovnaya_model"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# 1. Цитаты предрега (блоб 8603d29)
pre = subprocess.run(["git", "-C", str(OM), "cat-file", "-p", "8603d29"], capture_output=True, text=True, check=True).stdout.splitlines()
for n, key in ((16, "A1 — серии"), (20, "Стоимость в одном сеансе"), (81, "A1 подбиралась")):
    s = pre[n - 1]
    i = s.find(key)
    assert i >= 0, n
    print(f"8603d29:{n}: {s[i:i + 260]}")

# 2. Условия МПК по сериям (Slovo, протокол П fold1–5) — reports/mpk_results.csv
rows = list(csv.DictReader(open(OM / "reports/mpk_results.csv", encoding="utf-8")))
P5 = {f"fold{k}" for k in range(1, 6)}
cond = defaultdict(set)
runs = Counter()
for r in rows:
    if r["fold"] in P5:
        cond[(r["series"], r["dataset"])].add(r["condition"])
        runs[(r["series"], r["dataset"], r["condition"])] += 1
NOT_MPK = ("e1tr", "official", "e1_transformer", "slgcn", "stgcn", "e16_")
mpk = lambda c: not any(t in c for t in NOT_MPK)  # noqa: E731
seen, tot_c, tot_r = set(), 0, 0
for s in ("M1", "M2", "M3", "M4", "M5", "M7", "M8"):
    cs = sorted(c for c in cond[(s, "slovo")] if mpk(c))
    new = [c for c in cs if c.removeprefix("slovo_") not in seen]
    nr = sum(runs[(s, "slovo", c)] for c in cs)
    if s in ("M3", "M4", "M5", "M7"):
        tot_c += len([c for c in new if c != "slovo_a0"])
        tot_r += nr
    print(f"{s} Slovo МПК: условий {len(cs)}, новых {len(new)}, прогонов {nr}: {new}")
    seen |= {c.removeprefix("slovo_") for c in cs}
print(f"M3–M7 Slovo: новых вариантов МПК (без A0) {tot_c}, прогонов {tot_r}")
for s in ("M4", "M7", "M8"):
    cs = sorted(c for c in cond[(s, "bukva")] if mpk(c) and not c.startswith("pretrain"))
    print(f"{s} Bukva МПК: {len(cs)} {cs}")

# 3. Чем сравнивали: точка из таблицы = тест (predictions.csv) или валидация (best_val_top1)?
for d in ("M3/slovo_a_ema", "M1/slovo_a0"):
    n = k = 0
    vals = []
    for f in range(1, 6):
        rd = OM / "runs" / d / f"fold{f}" / "seed0"
        with open(rd / "predictions.csv", newline="", encoding="utf-8") as fh:
            c = [int(r["correct"]) for r in csv.DictReader(fh)]
        n, k = n + len(c), k + sum(c)
        vals.append(json.loads((rd / "metrics.json").read_text())["best_val_top1"])
    print(f"{d} seed0: тест по predictions.csv {100 * k / n:.2f} % (n {n}); среднее best_val_top1 {100 * np.mean(vals):.2f} %")
# код записи predictions.csv в коммите прогонов M3–M5 (5b83100) и M7 (fc26807)
for c in ("5b83100", "fc26807"):
    src = subprocess.run(["git", "-C", str(OM), "show", f"{c}:src/mpk/train.py"], capture_output=True, text=True, check=True).stdout
    L = src.splitlines()
    a = next(i for i, s in enumerate(L) if "predictions.csv" in s and "open(" in s)
    b = next(i for i, s in enumerate(L) if "контрольная точка" in s)
    t = next(i for i in range(a, a + 12) if 'tidx"]["test"]' in L[i])
    print(f"{c}:src/mpk/train.py:{b + 1}: {L[b].strip()[:80]} | :{a + 1}: {L[a].strip()[:60]} | :{t + 1}: {L[t].strip()[:70]}")

# 4. Те же ли фолды и тест, что в турнире
cur = sha(OM / "splits/slovo_p5.json")
for d in ("M3/slovo_a_ema/fold1/seed0", "M4/slovo_a_z/fold3/seed0", "M5/slovo_n4/fold5/seed0", "M7/slovo_d256_n6/fold2/seed0"):
    h = json.loads((OM / "runs" / d / "metrics.json").read_text())["inputs_sha256"].get("splits/slovo_p5.json")
    print(f"runs/{d}: sha256 разбиения = нынешнему slovo_p5: {h == cur}")
tp = OM / "runs/TURNIR/preds/Slovo/A1/native/scratch"
src = {}
ids_t = defaultdict(set)
for f in sorted(tp.glob("fold*__seed*.npz")):
    with np.load(f, allow_pickle=False) as z:
        role = z["role"]
        ids_t[f.name.split("__")[1]] |= set(z["ids"][role == "test"].tolist())
        src[f.name] = str(z["run"]).split("osnovnaya_model/")[-1].rsplit("/fold", 1)[0]
print("турнир Slovo A1, источники прогонов по затравкам:", dict(Counter((k.split("__")[1], v) for k, v in src.items())))
m3 = set()
for f in range(1, 6):
    with open(OM / f"runs/M3/slovo_a_ema/fold{f}/seed0/predictions.csv", newline="", encoding="utf-8") as fh:
        m3 |= {r["sample_id"] for r in csv.DictReader(fh)}
for s, v in sorted(ids_t.items()):
    print(f"турнир A1 {s[:-4]}: тестовых записей {len(v)}; = множеству теста M3 slovo_a_ema: {v == m3}")
ex = H / "_k2/obmen/k2_k3/0114_turnir_export/vectors/summary/Slovo/A1/single/1/native/scratch.csv.gz"
import gzip  # noqa: E402
er = list(csv.DictReader(gzip.open(ex, "rt", encoding="utf-8")))
print("выгрузка 0114 Slovo A1 single: строк", len(er), "исполнителей", len({r["signer"] for r in er}))
