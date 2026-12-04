# к1 0168: сверка правки сводки b4081b1 (функции из файла как есть, через ast) против f6a5a72. Синтетика LOSO, без данных.
# Запуск: python3 -I svod_k1.py <новый turnir_eval.py> <старый turnir_eval.py (f6a5a72)>
import ast, itertools, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

def load(path, want):
    L = Path(path).read_text().splitlines()
    i = next(k for k, l in enumerate(L) if l.startswith("FOLDS = "))
    if "замаскирована" in L[i + 1]:  # копия из обмена: имена фолдов замаскированы, функциям сводки не нужны
        L[i:i + 3] = ["FOLDS = {}"]
    ns = dict(np=np, defaultdict=defaultdict, Path=Path, itertools=itertools, BOOT={"UzSL": (2000, 0)})
    for node in ast.parse("\n".join(L)).body:
        if isinstance(node, ast.FunctionDef) and node.name in want:
            exec(compile(ast.Module([node], []), path, "exec"), ns)
    assert want <= ns.keys(), want - ns.keys()
    return ns

base = {"align", "probs_on", "correct_ens", "correct_mixed", "compositions", "per_signer", "boot", "paired"}
new, old = load(sys.argv[1], base | {"avail", "kmin", "groups"}), load(sys.argv[2], base)
cls = np.array([f"g{k}" for k in range(12)]); SIG = [f"S{k:02d}" for k in range(1, 11)] + ["other"]; PER = 30

def model(seed, drop=()):
    rng = np.random.default_rng(seed); out = {}
    gl = {s: cls[np.random.default_rng(i).integers(0, 12, PER)] for i, s in enumerate(SIG)}
    for k in range(5):
        q = [s for s in SIG if (s, k) not in drop]
        ids = np.concatenate([[f"{s}_{i:02d}" for i in range(PER)] for s in q]); o = np.argsort(ids)
        out[k] = dict(ids=ids[o], probs=rng.random((len(ids), 12)).astype(np.float16)[o], classes=cls,
                      signer=np.repeat(q, PER)[o], gloss=np.concatenate([gl[s] for s in q])[o])
    return out

# 1. без отбраковки — бит в бит со старым кодом
a, b = model(1), model(2)
ids, sg, gl = new["align"]([a, b]); i0, s0, g0 = old["align"]([a, b])
assert (ids == i0).all() and (sg == s0).all() and (gl == g0).all()
for N in range(1, 6):
    assert np.array_equal(new["correct_ens"](a, N, ids, gl), old["correct_ens"](a, N, ids, gl))
for cb in old["compositions"](2, 5, 5):
    assert np.array_equal(new["correct_mixed"]([a, b], cb, ids, gl), old["correct_mixed"]([a, b], cb, ids, gl))
print("1. без отбраковки: align, correct_ens N = 1..5, correct_mixed все 6 составов N = 5 — бит в бит со старым")

# 2. отбраковка: 3 затравки в фолде S07, 1 в S03 — исполнители на месте, N = 1 = среднее доступных затравок
drop = {("S07", 1), ("S07", 3), ("S07", 4), ("S03", 2)}
bd = model(2, drop); ids, sg, gl = new["align"]([a, bd]); c1 = new["correct_ens"](bd, 1, ids, gl)
r = sg == "S07"; have = [0, 2]
man = np.mean([cls[bd[k]["probs"][np.searchsorted(bd[k]["ids"], ids[r])].astype(np.float32).argmax(1)] == gl[r] for k in have], 0)
assert len(set(sg) - {"other"}) == 10 and np.allclose(c1[r], man) and new["kmin"](bd, ids) == 2
print("2. отбраковка 4 прогонов (3 в одном фолде): исполнителей 10, kmin 2, N = 1 у S07 = среднее затравок 0 и 2")

# 3. N > kmin: NaN — куда он доходит
c3 = new["correct_ens"](bd, 3, ids, gl)
print(f"3. correct_ens(N = 3) при kmin = 2: NaN у {int(np.isnan(c3).sum())} записей")
try:
    res = new["paired"](c3, new["correct_ens"](a, 1, ids, gl), sg, 0.95, "UzSL", True, 200)
    print(f"   paired не падает: delta = {res['delta']}, n_signers = {res['n_signers']}")
except Exception as e:
    print(f"   paired падает: {type(e).__name__}: {e}")

# 4. correct_mixed: состав больше доступных затравок — повтор затравки без сообщения
rows = sg == "S07"
x = new["correct_mixed"]([bd], (3,), ids[rows], gl[rows])
print(f"4. correct_mixed(состав 3) у фолда с 2 затравками: не падает, среднее {x.mean():.3f} (затравка взята дважды)")
