"""Общее для независимой проверки sweep (0202, к2): только чтение; вывод — через маску имён (коды S/C)."""
import gzip
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

H = Path.home() / "uzsign"
OM = H / "osnovnaya_model"
OB = H / "_k2" / "obmen"
EXP = OB / "k2_k3" / "0114_turnir_export"
TUR = OM / "runs" / "TURNIR"
sys.path.insert(0, str(H / "uzsign_ai_v2" / "src"))
from uzv2 import codes  # noqa: E402

_C = codes.load()
_NAMES = sorted({**_C["signers"], **_C["channels"]}.items(), key=lambda kv: -len(kv[0]))


def mask(s: str) -> str:
    s = codes.anon(str(s))
    for k, v in _NAMES:  # и без границ слов: путь …/<фолд>/seed1
        s = s.replace(k, v)
    return s.replace(str(Path.home()), "~")


def out(*a) -> None:
    print(mask(" ".join(str(x) for x in a)), flush=True)


def git(*a, repo=OM) -> str:
    return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True).stdout


PREREG = git("cat-file", "-p", "8603d29").split("\n")  # замороженный предрег (в выводе — только маска)

BOOTJ = json.loads((EXP / "bootstrap.json").read_text())
L = 2520  # НОК 1…10: value·L — целые


def vec(ds, model, kind="single", members=1, recipe=None, cond=None):
    """Вектор сводки 0114: (signer, value) в порядке файла; other выброшен."""
    recipe = recipe or ("shared" if model in ("SL-GCN", "ST-GCN") else "native")
    cond = cond or ("transfer" if ds == "UzSL" else "scratch")
    p = EXP / "vectors" / "summary" / ds / model / kind / str(members) / recipe / f"{cond}.csv.gz"
    with gzip.open(p, "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rec = [r["rec"] for r in rows]
    sg = np.array([r["signer"] for r in rows])
    v = np.array([float(r["value"]) for r in rows])
    keep = sg != "other"
    return np.array(rec)[keep], sg[keep], v[keep]


def per_signer(sg, v, order, exact=False):
    if exact:
        iv = np.rint(v * L).astype(np.int64)
        assert np.all(np.abs(v * L - iv) < 1e-6), "value·2520 не целое"
        num = np.array([iv[sg == s].sum() for s in order], dtype=np.int64)
    else:
        num = np.array([np.sum(v[sg == s]) for s in order])  # numpy.sum, float64, порядок файла
    den = np.array([(sg == s).sum() for s in order])
    return num, den


def order(ds):
    return list(BOOTJ["signer_order"][ds])


def boot_ci(d, ds, level, B=None):
    b0, seed = BOOTJ["BOOT"][ds]["B"], BOOTJ["BOOT"][ds]["seed"]
    B = B or b0
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(1)
    lo, hi = np.quantile(bs, [(1 - level) / 2, (1 + level) / 2])
    return 100 * d.mean(), 100 * lo, 100 * hi


def pair(a, b, ds, level=0.95, B=None):
    """a, b — (rec, sg, v) одних записей; Δ macro, ДИ, «хуже» по стенду (float) и точно (целые)."""
    assert list(a[0]) == list(b[0]) and list(a[1]) == list(b[1]), "записи сторон не совпали"
    od = order(ds)
    na, den = per_signer(a[1], a[2], od)
    nb, _ = per_signer(b[1], b[2], od)
    d = (na - nb) / den
    delta, lo, hi = boot_ci(d, ds, level, B)
    ia, _ = per_signer(a[1], a[2], od, exact=True)
    ib, _ = per_signer(b[1], b[2], od, exact=True)
    worse_float = int(np.sum(d < 0))
    worse_exact = int(np.sum(ia - ib < 0))
    ties = int(np.sum(ia - ib == 0))
    return dict(delta=delta, lo=lo, hi=hi, n=len(od), worse_float=worse_float, worse_exact=worse_exact, ties=ties,
                better_exact=int(np.sum(ia - ib > 0)))
