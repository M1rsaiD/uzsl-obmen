"""к2 0192, условие (а) к3 0065: по всем ячейкам preds — kmin = числу затравок и объединение записей затравок = пересечению
(только ids и role из npz; вероятности не читаются). Плюс C3: набор фолдов у ячеек одного набора одинаков. Печать — без имён фолдов."""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
PRED = Path.home() / "uzsign/osnovnaya_model/runs/TURNIR/preds"
bad, n, fold_sets = [], 0, defaultdict(dict)
for d in sorted({f.parent for f in PRED.rglob("*__seed*.npz")}):
    by = defaultdict(set)
    folds = set()
    for f in d.glob("*__seed*.npz"):
        fold, seed = f.stem.split("__seed")
        z = np.load(f)
        k = z["role"] == "test"
        if k.any():
            folds.add(fold)
            by[int(seed)] |= set(z["ids"][k].tolist())
    if not by:
        continue
    n += 1
    cell = str(d.relative_to(PRED))
    fold_sets[cell.split("/")[0]][cell] = frozenset(folds)
    sets = list(by.values())
    u, i = set().union(*sets), set.intersection(*sets)
    if u != i:
        bad.append(f"{cell}: затравок {len(by)}, объединение {len(u)}, пересечение {len(i)}")
print("ячеек с тестом:", n)
print("объединение ≠ пересечению:", len(bad))
for b in bad:
    print("  ", b)
for ds, cells in fold_sets.items():
    kinds = defaultdict(list)
    for c, fs in cells.items():
        kinds[fs].append(c)
    print(f"{ds}: ячеек {len(cells)}, разных наборов фолдов {len(kinds)}; фолдов: {sorted(len(fs) for fs in kinds)}")
    if len(kinds) > 1:
        top = max(kinds, key=lambda k: len(kinds[k]))
        for fs, cs in kinds.items():
            if fs != top:
                print("   иной набор:", cs, f"(фолдов {len(fs)}, нет {len(top - fs)}, лишних {len(fs - top)})")
