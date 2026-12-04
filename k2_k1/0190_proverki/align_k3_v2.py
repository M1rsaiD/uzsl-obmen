# к3 0063: что делает сводка turnir_eval (блоб 1792505, коммит f6a5a72) с затравкой без одного фолда — синтетика, LOSO корпуса
import ast, itertools, sys, tempfile
from collections import defaultdict
from pathlib import Path
import numpy as np

SRC = Path(sys.argv[1])
lines = SRC.read_text().splitlines()
if len(lines) > 42 and "замаскирована" in lines[41]:  # копия из обмена: строки 41–43 (FOLDS, маска) — функциям сводки не нужны
    assert lines[40].startswith("FOLDS = ") and "замаскирована" in lines[42]
    lines[40:43] = ["FOLDS = {}", "", ""]
tree = ast.parse("\n".join(lines))
want = {"avail", "kmin", "groups", "first_k", "load_pred", "load_model", "align", "probs_on", "correct_ens", "per_signer", "boot", "paired"}
ns = dict(np=np, defaultdict=defaultdict, Path=Path, itertools=itertools,
          BOOT={"UzSL": (10000, 20261104)})
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name in want:
        exec(compile(ast.Module([node], []), str(SRC), "exec"), ns)
assert want <= ns.keys()

rng = np.random.default_rng(0)
signers = [f"S{k:02d}" for k in range(1, 11)] + ["other"]
cls = np.array([f"g{k}" for k in range(20)])
per = 40  # записей теста на исполнителя
data = {s: (np.array([f"{s}_{i}" for i in range(per)]), rng.choice(cls, per)) for s in signers}

def write(d, drop=()):
    d.mkdir(parents=True)
    for s in signers:
        for seed in range(5):
            if (s, seed) in drop:
                continue  # прогон отбракован при выгрузке: файла нет
            ids, gl = data[s]
            np.savez(d / f"{s}__seed{seed}.npz", ids=ids, probs=rng.random((per, len(cls))).astype(np.float16),
                     classes=cls, signer=np.full(per, s), gloss=gl, role=np.full(per, "test"))

root = Path(tempfile.mkdtemp())
write(root / "A")                                    # полная модель
write(root / "B", drop={("S03", 2), ("S07", 4)})     # 2 отбракованных прогона в разных фолдах
ma, mb = ns["load_model"](root / "A"), ns["load_model"](root / "B")
print("затравок у B (n_seeds в сводке):", len(mb), "; записей по затравкам B:", sorted(len(v["ids"]) for v in mb.values()))
for name, ms in (("одна B (строка single)", [mb]), ("пара A − B", [ma, mb]), ("одна A", [ma])):
    ids, signer, gloss = ns["align"](ms)
    print(f"{name}: общих записей {len(ids)}, исполнителей в macro {len(set(signer) - {'other'})}, нет: {sorted(set(signers) - set(signer))}")
ids, signer, gloss = ns["align"]([ma, mb])
r = ns["paired"](ns["correct_ens"](ma, 1, ids, gloss), ns["correct_ens"](mb, 1, ids, gloss), signer, 0.95, "UzSL", True, 200)
print("paired n_signers:", r["n_signers"])
