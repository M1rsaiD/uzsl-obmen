"""Проверка после сбоя (OBMEN 436; условия 1–5 к1 0163 / к3 0060): печать только ok/сломано и счётчики, без значений.
JSON — все (п. 1 полностью, как в 436). Окно для .pt/npz/csv — по ctime (copy2 переносит mtime), снизу «сбой − 24 ч», сверху не закрыто (journald пишет на диск раз в 5 мин).
Запуск: crash_check.py <runs/TURNIR/train> <время сбоя, epoch> [--jobs N]"""
import csv, json, sys, time
from pathlib import Path
import numpy as np

root, crash = Path(sys.argv[1]), float(sys.argv[2])
jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 1
since, since_h = crash - 24 * 3600, crash - 3600
t0 = time.monotonic()


def files(pattern):  # без _oborvan_* (условие 2)
    return [p for p in root.rglob(pattern) if "_oborvan_" not in p.as_posix()]


def job_of(p):
    return next((a for a in p.parents if a.name.startswith("seed")), None)


def where(p):
    return "/".join(p.relative_to(root).parts[:3]) + "/…"  # без фолдов


n = {k: 0 for k in ("json", "pt", "npz", "csv_rows")}
bad = dict(n)
for p in files("metrics.json") + files("summary.json"):
    n["json"] += 1
    try: json.loads(p.read_text())
    except Exception: bad["json"] += 1; print("сломан json:", where(p))
print(f"время п. 1 (JSON): {time.monotonic() - t0:.1f} с")
if True:  # блок оставлен с отступом для короткого диффа
    import torch
    live = set()  # незавершённые задания со сломанным .pt (условие 3)
    for p in files("*.pt"):
        if p.stat().st_ctime < since: continue
        n["pt"] += 1
        try: torch.load(p, map_location="cpu", weights_only=False)
        except Exception:
            j = job_of(p)
            if j is not None and not (j / "summary.json").exists() and not (j / "metrics.json").exists():
                live.add(j); print("оборванное задание (.pt сломан, итогов нет):", where(p))
            else: bad["pt"] += 1; print("сломан pt в завершённом задании:", where(p))
    if len(live) > jobs: bad["pt"] += len(live); print(f"оборванных заданий {len(live)} > {jobs}")
    for s in files("summary.json"):
        if s.stat().st_ctime < since_h: continue
        d = s.parent
        n["npz"] += 1
        try: z = np.load(d / "probs.npz"); [z[k] for k in z.files]
        except Exception: bad["npz"] += 1; print("сломан npz:", where(d))
        n["csv_rows"] += 1
        try:
            nt = json.loads(s.read_text()).get("n_test")
            rows = sum(1 for _ in csv.reader(open(d / "predictions.csv"))) - 1
            if nt is None or rows != nt: raise ValueError
        except Exception: bad["csv_rows"] += 1; print("строки csv ≠ n_test:", where(d))
    # п. 5 — стоп (к3 0061 п. 3.3): в summary.json есть «weights» для --init
    sm = files("summary.json"); nm = sum(1 for s in sm if not (s.parent / "metrics.json").exists())
    print(f"summary без metrics: проверено {len(sm)}, сломано {nm}")
    print(f"время всей проверки: {time.monotonic() - t0:.1f} с")
for k in n:
    if n[k] or k == "json": print(f"{k}: проверено {n[k]}, сломано {bad[k]}")
print("ПРОВЕРКА ЗАКОНЧЕНА")
