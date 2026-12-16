"""(д) доп.: источники прогонов A1 на корпусе в турнире (только серия-каталог; имена фолдов НЕ печатаются). Только чтение.
CUDA_VISIBLE_DEVICES= nice -n 19 <python 3.14.7> -I -B v_d_corpus_src.py > v_d_corpus_src.out
"""
from collections import Counter
from pathlib import Path

import numpy as np

OM = Path.home() / "uzsign/osnovnaya_model"
d = OM / "runs/TURNIR/preds/UzSL/A1/native/transfer"
c = Counter()
for f in sorted(d.glob("*__seed*.npz")):
    with np.load(f, allow_pickle=False) as z:
        run = str(z["run"])
    parts = run.split("/")
    series = "/".join(parts[:-2]).split("uzsign/")[-1]  # без <фолд>/<seed>
    c[(f.name.rsplit("__", 1)[1][:-4], series)] += 1
print("UzSL A1 transfer:", dict(c))
