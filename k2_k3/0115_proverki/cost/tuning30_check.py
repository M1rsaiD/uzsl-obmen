"""(д) «≈ 30 условий» до турнира — только чтение.

CUDA_VISIBLE_DEVICES= nice -n 19 <python 3.14.7> -I -B tuning30_check.py > tuning30_check.out
Печатает только числа и имена условий (не исполнителей, не фолдов корпуса).
"""
import csv
import gzip
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path

H = Path.home() / "uzsign"
OM = H / "osnovnaya_model"

# 1. цитата: блоб 8603d29, строки 16 и 81
pre = subprocess.run(["git", "-C", str(OM), "cat-file", "-p", "8603d29"], capture_output=True, text=True, check=True).stdout.splitlines()
for n in (16, 81):
    s = pre[n - 1]
    i = s.find("A1 —") if n == 16 else 0
    print(f"8603d29:{n}: …{s[i:i + 175] if n == 16 else s}")

# 2. условия M3–M5 на Slovo (протокол П) и что за метрика в таблицах
rows = list(csv.DictReader(open(OM / "reports/mpk_results.csv", encoding="utf-8")))
S = defaultdict(list)
for r in rows:
    if r["dataset"] == "slovo" and r["series"] in ("M1", "M3", "M4", "M5") and r["fold"].startswith("fold"):
        S[(r["series"], r["condition"])].append(r)
cnt = {s: sorted(c for (ss, c) in S if ss == s) for s in ("M3", "M4", "M5")}
print("M3–M5, условий Slovo:", {s: len(v) for s, v in cnt.items()}, "всего", sum(map(len, cnt.values())))
for k in (("M1", "slovo_a0"), ("M3", "slovo_a_ema")):
    rs = [r for r in S[k] if r["seed"] == "0"]
    n = sum(int(r["n_test"]) for r in rs)
    t = sum(float(r["top1"]) * int(r["n_test"]) for r in rs) / n
    v = sum(float(r["best_val_top1"]) for r in rs) / len(rs)
    print(f"{k}: затравка 0, фолдов {len(rs)}, тест (по записям) {100 * t:.1f} %, n_test {n}; среднее best_val {100 * v:.1f} %")
print("mpk_tables.md: slovo_a_ema 70.7, Δ +1.7 — то есть по тесту, не по валидации")

# 3. M7: условия Slovo на slovo_p5 (новые сверх M3–M5)
m7 = {}
for c in sorted((OM / "runs/M7").glob("slovo_*")):
    ms = list(c.glob("fold*/seed*/metrics.json"))
    if ms:
        m7[c.name] = (len(ms), json.loads(ms[0].read_text())["config"]["data"]["split"])
print("M7 Slovo (прогонов, split):", m7)

# 4. хеш разбиения в прогонах M3/M7 = нынешний файл = разбиение турнира (предрег. разд. 2 п. 1)
cur = hashlib.sha256((OM / "splits/slovo_p5.json").read_bytes()).hexdigest()
for d in ("runs/M3/slovo_a_ema/fold1/seed0", "runs/M7/slovo_a_ema/fold1/seed1"):
    h = json.loads((OM / d / "metrics.json").read_text())["inputs_sha256"]["splits/slovo_p5.json"]
    print(d, "split sha256 = текущему:", h == cur, h[:16])
cb = hashlib.sha256((OM / "splits/bukva_p5.json").read_bytes()).hexdigest()
h = json.loads((OM / "runs/M7/bukva_a_ema/fold1/seed0/metrics.json").read_text())["inputs_sha256"]["splits/bukva_p5.json"]
print("runs/M7/bukva_a_ema/fold1/seed0 split sha256 = текущему bukva_p5:", h == cb, h[:16],
      "| абляций Bukva в M7:", len(list((OM / "runs/M7").glob("bukva_a_*"))))

# 5. тест Slovo в турнире (выгрузка 0114): записей и исполнителей
p = H / "_k2/obmen/k2_k3/0114_turnir_export/vectors/summary/Slovo/A1/single/1/native/scratch.csv.gz"
recs = list(csv.DictReader(gzip.open(p, "rt", encoding="utf-8")))
print("турнир, Slovo тест:", len(recs), "записей,", len({r["signer"] for r in recs}), "исполнителей")
