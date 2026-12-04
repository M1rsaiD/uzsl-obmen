"""к2 0191, У2 (к1 0166/0167, к3 0064): 10 отбракованных прогонов — вывод на HEAD на ГП в bf16 (как обучение: train.infer,
autocast bf16) и на ЦП в float32 (как выгрузка: m10_cache.one), сравнение класса по записям с predictions.csv обучения (столбец
pred). Метки не читаются; печать — только ячейка, затравка, n, d (число записей с другим классом) и допуск max(2; 0,5 % n)."""
import csv, sys
from pathlib import Path
import numpy as np, torch, yaml
OM = Path.home() / "uzsign/osnovnaya_model"
sys.path[:0] = [str(OM / "src"), str(OM.parent / "uzsign_e1/src")]
from mpk import train, augment  # noqa: E402
from mpk.model import build_model  # noqa: E402

def run(rd: Path, dev: torch.device) -> tuple[int, int]:
    cfg = yaml.safe_load((rd / "config.yaml").read_text())
    dc = cfg["data"]
    cfg = {**cfg, "device": dev.type}
    cfg["aug"].setdefault("window", "mpk")
    s = train.prepare_set(dc["dataset"], dc, cfg, dev, refit=bool(cfg["train"].get("merge_val", False)))
    ck = torch.load(rd / "best.pt", map_location=dev)
    assert ck["labels"][s["name"]] == s["labels"]
    m = build_model(cfg["model"], {s["name"]: len(s["labels"])}).to(dev)
    m.load_state_dict(ck["model"]); m.eval()
    T = cfg["model"]["T"]
    te = s["idx"]["test"]
    if dev.type == "cuda":
        lg, _ = train.infer(m, s["ds"], s["tidx"]["test"], T, 1024, s["name"])
    else:
        with torch.no_grad():
            lg = torch.cat([m(*augment.batch(s["ds"], torch.as_tensor(te[a:a + 256]), T, None, None), s["name"])["logits"].float()
                            for a in range(0, len(te), 256)])
    pred = {s["cache"]["clips"][i]["sample_id"]: s["labels"][k] for i, k in zip(te, lg.argmax(1).tolist())}
    with open(rd / "predictions.csv") as f:
        ref = {r["sample_id"]: r["pred"] for r in csv.DictReader(f)}
    assert pred.keys() == ref.keys(), "записи теста ≠ predictions.csv"
    return len(ref), sum(pred[k] != ref[k] for k in ref)

for p in sys.stdin.read().split():
    rd = Path(p); parts = rd.parts; i = (parts.index("train") if "train" in parts else parts.index("loso1b") - 1)
    cell = "/".join(parts[i + 1:i + 5])
    n, dg = run(rd, torch.device("cuda"))
    _, dc_ = run(rd, torch.device("cpu"))
    tol = max(2, 0.005 * n)
    print(f"{cell} затр. {rd.name[4:]} | n {n} | d ГП bf16 {dg} | d ЦП f32 {dc_} | допуск {tol:g} | ГП {'в допуске' if dg <= tol else 'ВНЕ'}", flush=True)
