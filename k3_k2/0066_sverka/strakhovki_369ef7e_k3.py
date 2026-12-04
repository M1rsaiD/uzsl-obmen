# к3 0066: страховки 369ef7e (дифф 0192 на копии f6a5a72 + ядро 0190) — C3 через same_folds на файлах, NaN через per_signer. Синтетика.
import ast, itertools, sys, tempfile
from collections import defaultdict
from pathlib import Path
import numpy as np
L = Path(sys.argv[1]).read_text(encoding="utf-8").split("\n")
if len(L) > 42 and "замаскирована" in L[41]:
    L[40:43] = ["FOLDS = {}", "", ""]
root = Path(tempfile.mkdtemp())
ns = dict(np=np, defaultdict=defaultdict, Path=Path, itertools=itertools, PRED=root)
for node in ast.parse("\n".join(L)).body:
    if isinstance(node, ast.FunctionDef) and node.name in {"same_folds", "per_signer", "avail", "groups", "probs_on", "correct_ens", "align"}:
        exec(compile(ast.Module([node], []), sys.argv[1], "exec"), ns)
SIG = [f"S{k:02d}" for k in range(1, 11)] + ["other"]
def cell(path, drop=()):
    d = root / path; d.mkdir(parents=True)
    for s in SIG:
        for k in range(5):
            if (s, k) not in drop:
                np.savez(d / f"{s}__seed{k}.npz", role=np.array(["test"] * 3), ids=np.array([f"{s}_{i}" for i in range(3)]))
def check(name):
    try:
        ns["same_folds"]("UzSL"); print(f"{name}: same_folds — проходит")
    except AssertionError as e:
        print(f"{name}: same_folds — AssertionError {e}")
cell("UzSL/A1/native/transfer", {("S03", 2), ("S07", 4)})          # отбраковка (i): фолды все
cell("UzSL/SL-GCN/shared/transfer")
check("C2 отбраковка 2 прогонов, фолды на месте")
cell("UzSL/ST-GCN/shared/transfer", {("S05", k) for k in range(5)})  # C3: у ячейки нет ни одной затравки в фолде S05
check("C3 фолд без затравок")
c = np.array([1.0, np.nan, 0.0]); sg = np.array(["S01", "S01", "S02"])
try:
    ns["per_signer"](c, sg); print("NaN: per_signer — проходит")
except AssertionError as e:
    print(f"NaN: per_signer — AssertionError {e}")
