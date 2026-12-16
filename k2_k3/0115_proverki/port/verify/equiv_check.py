"""Путь Sohn по умолчанию: sohn.py @a516167 (предобучение S+B, затравки 42–44) против @6343f1c (затравки 45–46, все
прогоны корпуса) и HEAD. Синтетика, ЦП. Сравниваются: инициализация SohnNet(1034) при затравках 42/45/46, preprocess,
augment (те же генераторы), schedules, 12 шагов train_step (8 частей, AWP с шага 4, late dropout с шага 6)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.home() / "uzsign/osnovnaya_model/src"))
from mpk import sohn as head  # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


old, mid = load("sohn_a516167"), load("sohn_6343f1c")
mods = {"a516167": old, "6343f1c": mid, "HEAD": head}
assert all(m.CFG == old.CFG for m in mods.values())


def sd(m):
    return {k: v.clone() for k, v in m.state_dict().items()}


# 1. инициализация
for s in (42, 45, 46):
    sds = {}
    for k, m in mods.items():
        torch.manual_seed(s)
        sds[k] = sd(m.SohnNet(1034, 192))
    ref = sds["a516167"]
    print(f"init seed{s}:", {k: list(v) == list(ref) and all(torch.equal(v[n], ref[n]) for n in ref) for k, v in sds.items()})

# 2–3. preprocess и augment
rng0 = np.random.default_rng(5)
eq_pre, eq_aug, n = True, True, 0
for T in (3, 40, 150, 400):
    x = rng0.uniform(0.2, 0.8, (T, 118, 2)).astype(np.float32)
    ab = rng0.random((T, 4)) < 0.2
    x[rng0.random(T) < 0.2, :21] = np.nan
    outs = {k: m.preprocess(x) for k, m in mods.items()}
    eq_pre &= all(np.array_equal(v, outs["a516167"]) for v in outs.values())
    for pos in range(25):
        a = {k: m.augment(x, ab, np.random.default_rng([42, pos])) for k, m in mods.items()}
        eq_aug &= all(np.array_equal(v, a["a516167"], equal_nan=True) for v in a.values())
        n += 1
print("preprocess равны:", eq_pre, "| augment равны (", n, "вызовов):", eq_aug)

# 4. расписания
print("schedules равны:", all(m.schedules(s, 1200) == old.schedules(s, 1200) for m in mods.values() for s in (0, 1, 59, 600, 1199)))

# 5. шаги обучения (ЦП, fp32)
rng1 = np.random.default_rng(9)
batches = []
for step in range(12):
    parts = []
    for p in range(8):
        xs = [old.preprocess(rng1.uniform(0.2, 0.8, (int(rng1.integers(10, 40)), 118, 2)).astype(np.float32)) for _ in range(3)]
        y = torch.tensor(rng1.integers(0, 1034, 3))
        parts.append((xs, y))
    batches.append(parts)
res = {}
for k, m in mods.items():
    torch.manual_seed(42)
    net = m.SohnNet(1034, 192)
    opt = m.RAdamLookahead(net.parameters())
    losses = []
    for step, parts in enumerate(batches):
        pp = []
        for xs, y in parts:
            xb, mb = m.collate(xs)
            pp.append((xb, mb, y))
        net.train()
        net.late_dropout_on = step >= 6
        lr, wd = m.schedules(step, 12)
        losses.append(m.train_step(net, opt, pp, lr, wd, awp_on=step >= 4, awp_lambda=0.2, ls=0.1, amp=False))
    res[k] = (losses, sd(net))
ref = res["a516167"]
for k, (l, s) in res.items():
    print(f"train 12 шагов {k}: потери равны {l == ref[0]}, веса и буферы равны "
          f"{all(torch.equal(s[n], ref[1][n]) for n in ref[1]) and list(s) == list(ref[1])}")
