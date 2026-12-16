"""(е) Проверка цены Sohn в турнире — только чтение, ЦП, без замера задержки (машина под нагрузкой).

CUDA_VISIBLE_DEVICES= nice -n 19 <python 3.14.7> -I -B sohn_cost_check.py > sohn_cost_check.out
1. Медиана длины записей кэша Sohn (cache/M13/*.npz, только offsets) — все записи и только тестовые (объединение тестов фолдов).
2. GFLOPs и параметры SohnNet (случайные веса, как turnir_cost.sohn_cell) при T = 32/47/61 — против reports/turnir_cost.json.
3. Задержки Sohn во всех трёх сеансах (git HEAD force 05.11, turnir_cost.json 05.12 09:00, force 05.12 09:10).
Печатает только числа; ни имён исполнителей, ни имён фолдов.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

H = Path.home() / "uzsign"
OM = H / "osnovnaya_model"
sys.path[:0] = [str(OM / "src")]
import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402
from mpk import sohn  # noqa: E402

print("torch", torch.__version__, "threads", torch.get_num_threads())

# 1. длины
SPL = {"slovo": OM / "splits/slovo_p5.json", "bukva": OM / "splits/bukva_p5.json", "uzsl": H / "uzsign_ai_v2/splits/uzsl_loso.json"}
for name, sp in SPL.items():
    with np.load(OM / f"cache/M13/{name}.npz", allow_pickle=False) as z:
        lens = np.diff(z["offsets"])
        ids = [c["sample_id"] for c in json.loads(str(z["clips"]))]
    folds = json.loads(sp.read_text())["folds"]
    test = set().union(*(set(map(str, f["test"])) for k, f in folds.items()))
    pos = {s: i for i, s in enumerate(map(str, ids))}
    tl = lens[[pos[s] for s in test if s in pos]]
    print(f"{name}: записей {len(lens)}, медиана {np.median(lens):g} (p50 m13_build {int(np.percentile(lens, 50))}); "
          f"тест (объединение {len(folds)} фолдов, найдено {len(tl)} из {len(test)}): медиана {np.median(tl):g}")

# 2. GFLOPs / параметры
cost = json.loads((OM / "reports/turnir_cost.json").read_text())
NCLS = {"Slovo": 1001, "Bukva": 33, "UzSL": 682}
for ds, T in (("Slovo", 32), ("Slovo", 47), ("Slovo", 61), ("Bukva", 47), ("UzSL", 47), ("UzSL", 61)):
    torch.manual_seed(0)
    net = sohn.SohnNet(NCLS[ds]).eval()
    x, mk = torch.randn(1, T, sohn.CHANNELS), torch.ones(1, T, dtype=torch.bool)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        net(x, mk)
    g, pm = fc.get_total_flops() / 1e9, sohn.keras_param_count(net)["trainable"] / 1e6
    j = cost[ds]["Sohn"]
    same = j["T"] == T
    if same:
        assert abs(g - j["gflops"]) < 1e-9 and abs(pm - j["params_m"]) < 1e-9, (ds, T, g, j)
    print(f"{ds} T={T}: GFLOPs {g:.6f}, парам. {pm:.6f} млн" + (f"  = turnir_cost.json ({j['gflops']:.6f}, {j['params_m']:.6f})" if same else ""))

# 3. задержки по сеансам
head = json.loads(subprocess.run(["git", "-C", str(OM), "show", "HEAD:reports/turnir_cost_force.json"], capture_output=True, text=True,
                                 check=True).stdout)
force = json.loads((OM / "reports/turnir_cost_force.json").read_text())
for lab, d in (("git HEAD force", head), ("turnir_cost.json", cost), ("force рабочий", force)):
    meta = {k: d[k] for k in ("when", "commit", "force", "load_avg_1min", "torch_threads", "cpu")}
    lat = {f"{ds}/{m}(T{r['T']})": round(r["latency_ms"], 3) for ds in NCLS for m, r in d.get(ds, {}).items() if m.startswith("Sohn")}
    print(lab, meta, lat)
