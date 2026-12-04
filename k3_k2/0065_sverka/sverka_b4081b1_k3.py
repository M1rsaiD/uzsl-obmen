# к3 0065: сверка правки к2 b4081b1 (дифф 0190 от 4fbb9a9, наложен на копию f6a5a72 — ядро, ханки 1–3) против исходной f6a5a72.
# Функции берутся через ast как есть; данные синтетические (LOSO: 10 исполнителей + other, 5 затравок). Меток и результатов нет.
import ast, itertools, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

WANT = {"load_pred", "load_model", "align", "avail", "kmin", "probs_on", "first_k", "groups", "correct_ens", "correct_mixed",
        "compositions", "correct_mixed_nested", "choose_mixed", "per_signer", "boot", "paired"}

def funcs(path):
    L = Path(path).read_text(encoding="utf-8").split("\n")
    if len(L) > 42 and "замаскирована" in L[41]:  # копия из обмена: FOLDS замаскирован
        L[40:43] = ["FOLDS = {}", "", ""]
    ns = dict(np=np, defaultdict=defaultdict, Path=Path, itertools=itertools, BOOT={"UzSL": (10000, 20261104)})
    for node in ast.parse("\n".join(L)).body:
        if isinstance(node, ast.FunctionDef) and node.name in WANT:
            exec(compile(ast.Module([node], []), str(path), "exec"), ns)
    return type("M", (), {k: staticmethod(v) for k, v in ns.items() if k in WANT})

new, old = funcs(sys.argv[1]), funcs(sys.argv[2])
CLS = np.array([f"g{k}" for k in range(12)])
SIG = [f"S{k:02d}" for k in range(1, 11)] + ["other"]
PER = 30

def model(seed, drop=(), cut=()):
    """drop — (исполнитель, затравка) без файла; cut — (исполнитель, затравка): у затравки нет первых 5 записей фолда."""
    rng = np.random.default_rng(seed)
    gl = {s: CLS[np.random.default_rng(SIG.index(s)).integers(0, len(CLS), PER)] for s in SIG}
    out = {}
    for k in range(5):
        q = []
        for s in SIG:
            if (s, k) in drop:
                continue
            sl = slice(5, PER) if (s, k) in cut else slice(0, PER)
            q.append((s, np.array([f"{s}_{i:02d}" for i in range(PER)])[sl], rng.random((PER, len(CLS))).astype(np.float16)[sl], gl[s][sl]))
        ids = np.concatenate([x[1] for x in q]); o = np.argsort(ids)
        out[k] = dict(ids=ids[o], probs=np.concatenate([x[2] for x in q])[o], classes=CLS,
                      signer=np.concatenate([np.full(len(x[1]), x[0]) for x in q])[o], gloss=np.concatenate([x[3] for x in q])[o])
    return out

def nsig(sg):
    return len(set(sg) - {"other"})

def run(name, f):
    try:
        print(f"{name}: {f()}")
    except AssertionError as e:
        print(f"{name}: AssertionError {e}")

# C1 — без отбраковки новое = старое побитно (align, ens N = 1–5, mixed, nested N = 3, 5)
def c1():
    a, b = model(1), model(2)
    io, so, go = old.align([a, b]); i, s, g = new.align([a, b])
    ok = [io.tolist() == i.tolist(), (so == s).all(), (go == g).all()]
    ok += [np.array_equal(old.correct_ens(a, N, i, g), new.correct_ens(a, N, i, g)) for N in range(1, 6)]
    ok += [np.array_equal(old.correct_mixed([a, b], cb, i, g), new.correct_mixed([a, b], cb, i, g)) for cb in ((1, 2), (3, 0), (2, 3), (5, 5))]
    for N in (3, 5):
        x, y = old.correct_mixed_nested([a, b], ["a", "b"], N, i, g, s), new.correct_mixed_nested([a, b], ["a", "b"], N, i, g, s)
        ok.append(np.array_equal(x[0], y[0]) and x[1] == y[1])
    return f"совпало {sum(ok)} из {len(ok)}"

# C2 — отбраковка к2 (3 прогона, 2 фолда): исполнители, kmin, N = 1 — среднее по затравкам фолда
DROP = {("S03", 2), ("S07", 4), ("S07", 1)}
def c2():
    a, b = model(1), model(2, DROP)
    i, s, g = new.align([a, b]); io, so, _ = old.align([a, b])
    c = new.correct_ens(b, 1, i, g)
    ref = np.zeros(len(i))
    for sgn in SIG:
        r = s == sgn
        have = [k for k in range(5) if (sgn, k) not in DROP]
        ref[r] = np.mean([CLS[b[k]["probs"][np.searchsorted(b[k]["ids"], i[r])].astype(np.float32).argmax(1)] == g[r] for k in have], 0)
    p = new.paired(new.correct_ens(a, 1, i, g), c, s, 0.95, "UzSL", True, 200)["n_signers"]
    return (f"старое — исполнителей {nsig(so)}; новое — исполнителей {nsig(s)}, записей {len(i)}, kmin {new.kmin(b, i)}, "
            f"paired n_signers {p}, N=1 = среднее по затравкам фолда: {np.array_equal(c, ref)}, ens N=4 NaN у S07: {np.isnan(new.correct_ens(b, 4, i, g)[s == 'S07']).all()}")

# C3 — у модели B нет ни одной затравки в фолде S05 (k_f = 0): по У1 к1 — стоп
def c3():
    a, b = model(1), model(2, {("S05", k) for k in range(5)})
    i, s, g = new.align([a, b])
    return f"исполнителей {nsig(s)}, S05 в сводке: {'S05' in set(s)}, kmin {new.kmin(b, i)} — падения нет"

# C4 — состав больше доступных затравок в фолде: correct_mixed (0, 5), у B в S07 — 3 затравки
def c4():
    a, b = model(1), model(2, DROP)
    i, s, g = new.align([a, b])
    c = new.correct_mixed([a, b], (0, 5), i, g)
    return f"считается без ошибки: {not np.isnan(c).any()}; у S07 затравок B {int(new.avail(b, i)[:, s == 'S07'].sum(0).min())}, а в составе 5 — затравки повторяются"

# C5 — у затравки 3 нет части записей фолда S02 (не весь фолд): старое и новое расходятся
def c5():
    b = model(2, cut={("S02", 3)})
    io, so, go = old.align([b]); i, s, g = new.align([b])
    return f"записей: старое {len(io)}, новое {len(i)}; kmin {new.kmin(b, i)} — без отбраковки, но не побитно"

for n, f in (("C1 без отбраковки", c1), ("C2 отбраковка к2", c2), ("C3 фолд без затравок", c3), ("C4 состав > затравок", c4), ("C5 часть записей", c5)):
    run(n, f)
