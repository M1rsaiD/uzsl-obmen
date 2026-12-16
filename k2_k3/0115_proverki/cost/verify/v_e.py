"""Независимая проверка (е) цены Sohn — только чтение, ЦП; задержку НЕ мерит (ПК под нагрузкой), GFLOPs считает.

CUDA_VISIBLE_DEVICES= nice -n 19 <python 3.14.7> -I -B v_e.py > v_e.out
Печатает только числа; ни id записей, ни исполнителей, ни имён фолдов корпуса.
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

H = Path.home() / "uzsign"
OM = H / "osnovnaya_model"
OB = H / "_k2/obmen"
sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
git = lambda *a: subprocess.run(["git", "-C", str(OM), *a], capture_output=True, check=True).stdout  # noqa: E731

# 1. Все версии файлов цены
F = {"reports/turnir_cost.json": (OM / "reports/turnir_cost.json").read_bytes(),
     "reports/turnir_cost.json.bak_0512": (OM / "reports/turnir_cost.json.bak_0512").read_bytes(),
     "obmen k2_k3/0109_itogi/turnir_cost.json": (OB / "k2_k3/0109_itogi/turnir_cost.json").read_bytes(),
     "obmen k2_k1/0197_itogi/turnir_cost.json": (OB / "k2_k1/0197_itogi/turnir_cost.json").read_bytes(),
     "reports/turnir_cost_force.json (рабочий)": (OM / "reports/turnir_cost_force.json").read_bytes(),
     "obmen 0114 cost/turnir_cost_force.json": (OB / "k2_k3/0114_turnir_export/cost/turnir_cost_force.json").read_bytes(),
     "git HEAD:reports/turnir_cost_force.json": git("show", "HEAD:reports/turnir_cost_force.json"),
     "reports/m13_cost.json (M13, 23.11)": (OM / "reports/m13_cost.json").read_bytes()}
J = {k: json.loads(v) for k, v in F.items()}
for k, v in F.items():
    d = J[k]
    print(f"{sha(v)[:16]}  {k}: when {d.get('when')}, commit {d.get('commit')}, force {d.get('force')}, "
          f"load {d['load_avg_1min']:.2f}, threads {d['torch_threads']}, cpu {d['cpu']}")
off, frc, old = J["reports/turnir_cost.json"], J["reports/turnir_cost_force.json (рабочий)"], J["git HEAD:reports/turnir_cost_force.json"]
mt = datetime.fromtimestamp((OM / "reports/turnir_cost.json").stat().st_mtime)
print("официальный: записан", mt.strftime("%F %T"), "| старт", off["when"], "| ячеек", sum(len(v) for v in off.values() if isinstance(v, dict)),
      "| ключи верхнего уровня:", sorted(k for k, v in off.items() if not isinstance(v, dict)))

# 2. Sohn во всех сеансах
for lab, d in (("05.11 force (git HEAD)", old), ("05.12 09:00 официальный", off), ("05.12 09:10 force", frc)):
    print(lab, {f"{ds}/{m}": (r["T"], round(r["gflops"], 4), round(r["latency_ms"], 3)) for ds in ("Slovo", "Bukva", "UzSL")
                for m, r in d.get(ds, {}).items() if m.startswith("Sohn")})
s13 = J["reports/m13_cost.json (M13, 23.11)"]["sohn"]
print("M13 23.11 (1 поток), Sohn голова Slovo:", {k: (round(v["gflops_single"], 4), round(v["cpu_latency_ms_single"], 3)) for k, v in s13.items()})

# 3. Повтор 09:00 → 09:10: отношение задержек (по меньшему из двух — порог 5 мс)
rat = []
for ds, v in off.items():
    if isinstance(v, dict):
        for m, r in v.items():
            a, b = r["latency_ms"], frc[ds][m]["latency_ms"]
            assert r["gflops"] == frc[ds][m]["gflops"] and r["T"] == frc[ds][m]["T"]
            rat.append((max(a, b) / min(a, b), min(a, b), ds, m, a, b))
hi = max(x for x in rat if x[1] >= 5)
lo = max(x for x in rat if x[1] < 5)
print(f"≥ 5 мс: макс. ×{hi[0]:.4f} ({hi[2]} {hi[3]} {hi[4]:.3f} → {hi[5]:.3f}); < 5 мс: макс. ×{lo[0]:.4f} ({lo[2]} {lo[3]} {lo[4]:.3f} → {lo[5]:.3f})")
both5 = [x for x in rat if min(x[4], x[5]) >= 5 or max(x[4], x[5]) < 5]
print("если делить по ОБОИМ замерам (≥5 у обоих / <5 у обоих):",
      f"≥5 до ×{max(x[0] for x in both5 if x[1] >= 5):.3f}, <5 до ×{max(x[0] for x in both5 if x[1] < 5):.3f};",
      "через порог:", [(x[2], x[3], round(x[4], 2), round(x[5], 2)) for x in rat if x not in both5])

# 4. Сводка стенда: откуда числа у к3
s1 = (OB / "k2_k3/0112_v3/turnir_summary.csv").read_bytes()
s2 = (OM / "runs/TURNIR/turnir_summary.csv").read_bytes()
print("0112_v3/turnir_summary.csv = runs/TURNIR/turnir_summary.csv:", sha(s1) == sha(s2), sha(s1)[:16])
S = list(csv.DictReader(open(OB / "k2_k3/0112_v3/turnir_summary.csv", encoding="utf-8")))
pick = lambda ds, m, kind="single", mem="1", rec="native": next(  # noqa: E731
    (r for r in S if (r["dataset"], r["model"], r["kind"], r["members"], r["recipe"]) == (ds, m, kind, mem, rec)
     and r["condition"] == ("transfer" if ds == "UzSL" else "scratch")), None)
for ds in ("Slovo", "Bukva", "UzSL"):
    r, e = pick(ds, "Sohn"), pick(ds, "Sohn", "ens_homo", "5")
    print(f"сводка {ds} Sohn: gflops {r['gflops']}, мс {r['latency_ms']}, парам {r['params_m']}; ×5: gflops {e['gflops']}, мс {e['latency_ms']}"
          f" (= 5× одиночной: {abs(float(e['latency_ms']) - 5 * off[ds]['Sohn']['latency_ms']) < 1e-3})")
    assert abs(float(r["gflops"]) - off[ds]["Sohn"]["gflops"]) < 1e-4 and abs(float(r["latency_ms"]) - off[ds]["Sohn"]["latency_ms"]) < 1e-4
TJ = json.loads((OB / "stat1/out/turnir.json").read_text())
for r in TJ["summary"]:
    if r["model"] == "Sohn" and r["kind"] == "single" and r["recipe"] == "native" and r["condition"] in ("scratch", "transfer"):
        print("turnir.json к3:", r["dataset"], r["condition"], r["gflops"], r["latency_ms"], r["params_m"])
print("turnir.json source:", TJ["source"])

# 5. sweep: GFLOPs и точность A1/A2/Sohn (главная строка)
for ds in ("Slovo", "Bukva", "UzSL"):
    print(ds, {m: (pick(ds, m)["gflops"], pick(ds, m)["latency_ms"], pick(ds, m)["top1"]) for m in ("Sohn", "A1", "A2", "MPK_large")})

# 6. Медианы длин (окно Sohn) — info.json сборки и offsets кэша
sys.path[:0] = [str(OM / "src")]
SPL = {"slovo": OM / "splits/slovo_p5.json", "bukva": OM / "splits/bukva_p5.json", "uzsl": H / "uzsign_ai_v2/splits/uzsl_loso.json"}
for name, sp in SPL.items():
    info = json.loads((OM / f"cache/M13/{name}_info.json").read_text())
    with np.load(OM / f"cache/M13/{name}.npz", allow_pickle=False) as z:
        L = np.diff(z["offsets"])
        ids = [c["sample_id"] for c in json.loads(str(z["clips"]))]
    folds = json.loads(sp.read_text())["folds"]
    test = set().union(*(set(map(str, f["test"])) for f in folds.values()))
    pos = {str(s): i for i, s in enumerate(ids)}
    tl = L[[pos[s] for s in test if s in pos]]
    print(f"{name}: info n {info['n']}, перцентили [0,50,90,99,100] {info['len_after_fps_pct']}, пересэмпл. {info['resampled_to_30']}; "
          f"offsets: n {len(L)}, медиана {np.median(L):g}; тест (объед. {len(folds)} фолдов) n {len(tl)}, медиана {np.median(tl):g}")

# 7. GFLOPs/параметры SohnNet (как turnir_cost.sohn_cell) — сверка с JSON; MAX_LEN
import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402
from mpk import sohn  # noqa: E402
print("torch", torch.__version__, "| MAX_LEN", sohn.MAX_LEN, "| CHANNELS", sohn.CHANNELS)
NC = {"Slovo": 1001, "Bukva": 33, "UzSL": 682}
for ds, T in (("Slovo", 47), ("Bukva", 47), ("UzSL", 61), ("UzSL", 47), ("Slovo", 61)):
    torch.manual_seed(0)
    net = sohn.SohnNet(NC[ds]).eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        net(torch.randn(1, T, sohn.CHANNELS), torch.ones(1, T, dtype=torch.bool))
    g, p = fc.get_total_flops() / 1e9, sohn.keras_param_count(net)["trainable"] / 1e6
    j = off[ds]["Sohn"]
    tag = f"= JSON: {abs(g - j['gflops']) < 1e-12 and abs(p - j['params_m']) < 1e-12}" if j["T"] == T else ""
    print(f"{ds} T={T}: GFLOPs {g:.6f}, парам. {p:.6f} млн {tag}")

# 8. torch в системе
import importlib.metadata as md  # noqa: E402
print("установлен torch:", md.version("torch"), "| os.cpu_count", os.cpu_count())
