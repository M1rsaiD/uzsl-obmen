"""0179 (к1 0178 п. 3): M12 — столбец «доля исполнителей с ухудшением»: счёт кода (float) против точного (Fraction).

Только чтение runs/*/predictions.csv. Функции — из самих скриптов таблиц (импорт ничего не пишет: main() под
__name__ == "__main__"; запуск с -B — без __pycache__ в репозитории). Имена исполнителей не печатаются — только числа.
CUDA_VISIBLE_DEVICES= nice -n 19 <python 3.14.7> -B m12_ties_k2.py
"""
import json
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

OM = (Path.home() / "uzsign/osnovnaya_model")
sys.path.insert(0, str(OM / "scripts"))
import m11_tables as T  # noqa: E402
import m12_3_tables as M3  # noqa: E402
import m12_4_tables as M4  # noqa: E402


def exact(dirs):
    """Запись -> Fraction(k, n) (k верных из n прогонов); исполнитель -> точное среднее по своим записям."""
    by = defaultdict(list)
    for d in dirs:
        for k, r in T.read(d / "predictions.csv").items():
            by[k].append(r)
    sig = defaultdict(list)
    for k, rs in by.items():
        assert len({r["signer"] for r in rs}) == 1, k
        sig[rs[0]["signer"]].append(Fraction(sum(r["c1"] for r in rs), len(rs)))
    acc = {s: sum(v, Fraction(0)) / len(v) for s, v in sig.items()}
    return acc, {s: len(v) for s, v in sig.items()}, sorted({len(rs) for rs in by.values()}), set(by)


def cell(name, printed_share, printed_delta, A, Bd, level):
    ma, mb = T.model(A), T.model(Bd)
    dd, lo, hi, n = T.paired(ma, mb, level)
    fa, fb = T.signer_acc(ma), T.signer_acc(mb)
    code = float(np.mean([fa[s] < fb[s] for s in fa]))          # строка кода таблицы как есть
    ea, na, runs_a, ida = exact(A)
    eb, nb, runs_b, idb = exact(Bd)
    assert set(ea) == set(fa) == set(eb) == set(fb) and ida == idb and na == nb
    S = sorted(ea)
    noise = max(max(abs(fa[s] - float(ea[s])), abs(fb[s] - float(eb[s]))) for s in S)
    k_code = sum(fa[s] < fb[s] for s in S)
    k_exact = sum(ea[s] < eb[s] for s in S)
    ties = [s for s in S if ea[s] == eb[s]]
    t_lt = sum(fa[s] < fb[s] for s in ties)
    t_gt = sum(fa[s] > fb[s] for s in ties)
    t_eq = sum(fa[s] == fb[s] for s in ties)
    nonties_disagree = sum((fa[s] < fb[s]) != (ea[s] < eb[s]) for s in S if s not in ties)
    min_nz = min(abs(ea[s] - eb[s]) for s in S if ea[s] != eb[s])
    k_tol = sum(fa[s] < fb[s] - 1e-9 for s in S)
    ex_share = Fraction(k_exact, len(S))
    out = {
        "cell": name, "signers": len(S), "records": len(ida), "runs_per_record": [runs_a, runs_b],
        "records_per_signer_min_max": [min(na.values()), max(na.values())],
        "delta_ci_recomputed": f"{dd:+.2f} [{lo:+.2f}; {hi:+.2f}] ({n} зап.)", "delta_ci_printed": printed_delta,
        "share_printed": printed_share, "share_code_recomputed": f"{100 * code:.0f} % ({k_code} из {len(S)})",
        "share_exact": f"{100 * float(ex_share):.0f} % ({k_exact} из {len(S)}; {100 * float(ex_share):.4f} %)",
        "exact_ties": len(ties), "ties_float_lt_counted_worse": t_lt, "ties_float_gt": t_gt, "ties_float_eq": t_eq,
        "non_ties_where_float_sign_differs": nonties_disagree,
        "max_abs_float_minus_exact_per_signer": float(noise),
        "min_nonzero_exact_diff": f"{min_nz} = {float(min_nz):.6g}",
        "share_with_tolerance_1e-9": f"{k_tol} из {len(S)}",
        "printed_changes": f"{100 * code:.0f}" != f"{100 * float(ex_share):.0f}",
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def main():
    res = []
    rows = {ln.split("|")[1].strip(): ln for ln in (OM / "reports/m12_3_tables.md").read_text().splitlines()
            if ln.startswith("| ") and "ensaug" in ln and "15 / 15" in ln}
    sel = {int(k): v for k, v in json.loads(M3.SEL.read_text()).items()}
    for N in M3.NS:
        cols = [c.strip() for c in rows[str(N)].split("|")]
        w, c = sel[N]["winner"], sel[N]["best_control"]
        W, C = M3.dirs(N, w, (0, 1, 2)), M3.dirs(N, c, (0, 1, 2))
        assert len(W) == len(C) == 15
        level = M3.LEVEL if N in M3.MAIN else 0.95
        res.append(cell(f"M12-3 N={N}: {w} − {c} (m12_3_tables.md)", cols[9], cols[5], W, C, level))
    row4 = next(ln for ln in (OM / "reports/m12_4_tables.md").read_text().splitlines() if ln.startswith("| линейная − без"))
    cols = [c.strip() for c in row4.split("|")]
    L, Nn = M4.dirs(M4.B["linear"]), M4.dirs(M4.B["none"])
    assert len(L) == len(Nn) == 15
    res.append(cell("M12-4 ★: linear − none (m12_4_tables.md)", cols[5], f"{cols[3]} ({cols[2]} зап.)", L, Nn, 0.99))
    print("\nИТОГ: ячейка | печать | точно | ничьих | из них float '<' | печать меняется")
    for r in res:
        print(f"{r['cell']} | {r['share_printed']} | {r['share_exact']} | {r['exact_ties']} | "
              f"{r['ties_float_lt_counted_worse']} | {r['printed_changes']}")


if __name__ == "__main__":
    main()
