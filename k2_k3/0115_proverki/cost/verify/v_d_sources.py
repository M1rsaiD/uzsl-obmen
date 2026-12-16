"""(д) доп.: из каких прогонов собраны модели МПК турнира на Slovo/Bukva (поле run в npz стенда) — только чтение.
CUDA_VISIBLE_DEVICES= nice -n 19 <python 3.14.7> -I -B v_d_sources.py > v_d_sources.out
"""
from collections import Counter
from pathlib import Path

import numpy as np

OM = Path.home() / "uzsign/osnovnaya_model"
for ds in ("Slovo", "Bukva"):
    for m in ("A1", "A2", "MPK_large"):
        c = Counter()
        for f in sorted((OM / "runs/TURNIR/preds" / ds / m / "native/scratch").glob("fold*__seed*.npz")):
            with np.load(f, allow_pickle=False) as z:
                c[(f.name.split("__")[1][:-4], str(z["run"]).split("osnovnaya_model/")[-1].rsplit("/fold", 1)[0])] += 1
        print(ds, m, dict(c))
