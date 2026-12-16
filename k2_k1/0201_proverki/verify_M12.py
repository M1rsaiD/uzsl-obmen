"""Состязательная проверка ответа по M12 (к1 0178 §3): «доля исполнителей с ухудшением» в M12-3 и M12-4.

Только чтение: predictions.csv, m12_3_select.json, таблицы. Свой счёт (свой загрузчик, точная арифметика
Fraction и целые суммы) + сверка с float-выходом самого кода (m11_tables.model/signer_acc, m12_*_tables.dirs).
Запуск: CUDA_VISIBLE_DEVICES= nice -n 19 <python 3.14.7> -B verify_M12.py > verify_M12.out
Имена исполнителей не печатаются (только порядковый номер в отсортированном списке и число записей).
"""
import csv
import json
import os
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True  # не создавать __pycache__ в репозитории
OM = Path.home() / "uzsign/osnovnaya_model"
RUNS = OM / "runs"
sys.path.insert(0, str(OM / "scripts"))
import m11_tables as M11  # noqa: E402  (только функции; main() таблиц не вызывается — он пишет reports/)
import m12_3_tables as T3  # noqa: E402
import m12_4_tables as T4  # noqa: E402

SEL = json.loads((OM / "reports/m12_3_select.json").read_text())
LEVEL3 = 1 - 0.01 / 3


def my_dirs(rel: str, pat: str, seeds=(0, 1, 2)) -> list[Path]:
    # свой список: затравка-основной порядок, внутри — фолды по имени (так же собирают dirs() в обоих скриптах)
    return [d for s in seeds for d in sorted((RUNS / rel).glob(f"{pat}/seed{s}")) if (d / "predictions.csv").is_file()]


def load(dirs: list[Path]):
    """sid -> {signer, ks:[0/1 по прогонам в порядке dirs]}; порядок вставки = порядок первого появления (как в model())."""
    rec = {}
    for d in dirs:
        seen = set()
        with open(d / "predictions.csv", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                sid = r["sample_id"]
                assert sid not in seen, f"дубль sample_id в одном файле {d}"
                seen.add(sid)
                assert r["correct"] in ("0", "1"), r["correct"]
                e = rec.setdefault(sid, {"signer": r["signer_id"], "ks": []})
                assert e["signer"] == r["signer_id"]
                e["ks"].append(int(r["correct"]))
    return rec


def per_signer(rec):
    """исполнитель -> (точное Fraction, сумма k (целое), n на запись, число записей, float как в коде (свой повтор))."""
    by = defaultdict(list)
    for sid, e in rec.items():
        by[e["signer"]].append(e["ks"])
    out = {}
    for s, lst in sorted(by.items()):
        ns = {len(ks) for ks in lst}
        exact = sum((Fraction(sum(ks), len(ks)) for ks in lst), Fraction(0)) / len(lst)
        flt = float(np.mean([np.mean(ks) for ks in lst]))  # = model(): np.mean по прогонам; signer_acc(): np.mean по записям
        out[s] = (exact, sum(sum(ks) for ks in lst), ns, len(lst), flt)
    return out


def check_cell(name, dA, dB, code_dirsA, code_dirsB, level, table_row):
    print(f"\n=== {name}")
    assert [str(p) for p in dA] == [str(p) for p in code_dirsA], "мой список прогонов A ≠ dirs() кода"
    assert [str(p) for p in dB] == [str(p) for p in code_dirsB], "мой список прогонов B ≠ dirs() кода"
    assert len(dA) == 15 and len(dB) == 15
    rA, rB = load(dA), load(dB)
    assert set(rA) == set(rB), "наборы записей плеч различаются"
    nA = {len(e["ks"]) for e in rA.values()}
    nB = {len(e["ks"]) for e in rB.values()}
    print(f"прогонов {len(dA)}/{len(dB)}; записей {len(rA)}; прогонов на запись A {sorted(nA)}, B {sorted(nB)}")
    sA, sB = per_signer(rA), per_signer(rB)
    assert list(sA) == list(sB), "исполнители различаются"
    for s in sA:
        assert sA[s][3] == sB[s][3], "число записей исполнителя различается"
        assert {sid for sid, e in rA.items() if e["signer"] == s} == {sid for sid, e in rB.items() if e["signer"] == s}
    Ns = [sA[s][3] for s in sA]
    print(f"исполнителей {len(sA)}; записей на исполнителя {min(Ns)}–{max(Ns)}")
    # float-выход самого кода
    mA, mB = M11.model(code_dirsA), M11.model(code_dirsB)
    cA, cB = M11.signer_acc(mA), M11.signer_acc(mB)
    assert list(cA) == list(sA) and all(cA[s] == sA[s][4] for s in sA) and all(cB[s] == sB[s][4] for s in sB), \
        "мой повтор float ≠ signer_acc кода (бит в бит)"
    code_worse = sum(cA[s] < cB[s] for s in cA)
    code_share = np.mean([cA[s] < cB[s] for s in cA])
    # точный счёт двумя способами: Fraction и целые суммы (при n = 3 у всех записей и равных N_s)
    ex = {s: (sA[s][0] > sB[s][0]) - (sA[s][0] < sB[s][0]) for s in sA}
    if nA == nB == {3}:
        ex_int = {s: (sA[s][1] > sB[s][1]) - (sA[s][1] < sB[s][1]) for s in sA}
        assert ex_int == ex, "Fraction и целые суммы расходятся"
    worse_x = sum(v < 0 for v in ex.values())
    ties = [s for s in sA if ex[s] == 0]
    tie_lt = sum(cA[s] < cB[s] for s in ties)
    tie_gt = sum(cA[s] > cB[s] for s in ties)
    tie_eq = sum(cA[s] == cB[s] for s in ties)
    fs = {s: (cA[s] > cB[s]) - (cA[s] < cB[s]) for s in sA}
    dis_nontie = sum(fs[s] != ex[s] for s in sA if ex[s] != 0)
    nz = [abs(sA[s][0] - sB[s][0]) for s in sA if ex[s] != 0]
    err = max(max(abs(Fraction(cA[s]) - sA[s][0]), abs(Fraction(cB[s]) - sB[s][0])) for s in sA)
    tol = 1e-9
    tol_worse = sum(cA[s] < cB[s] - tol for s in sA)
    n = len(sA)
    print(f"код (float <): хуже {code_worse} из {n} → печать «{100 * code_share:.0f} %» | в таблице: «{table_row}»")
    print(f"точно: хуже {worse_x}, ничьих {len(ties)}, лучше {sum(v > 0 for v in ex.values())} → «{100 * worse_x / n:.0f} %»")
    print(f"ничьи по float: < (засчитано «хуже») {tie_lt}, > {tie_gt}, == {tie_eq}; расхождений знака вне ничьих: {dis_nontie}")
    print(f"max |float − точно| на исполнителя = {float(err):.3g}; мин. ненулевая точная разность = {min(nz)} ≈ {float(min(nz)):.4f} "
          f"(шаг сетки 1/(3·N_s) ≥ 1/{3 * max(Ns)}); счёт с допуском a < b − {tol:g}: {tol_worse}")
    for s in ties:
        if cA[s] < cB[s]:
            i = list(sA).index(s)
            print(f"   ничья → «хуже»: исп. #{i} из {n} (N_s = {sA[s][3]}), точно {sA[s][0]} = {sB[s][0]}; "
                  f"float {cA[s]!r} < {cB[s]!r}")
    dd, lo, hi, nn = M11.paired(mA, mB, level)
    print(f"Δ [ДИ {100 * level:.2f} %] кодом: {dd:+.2f} [{lo:+.2f}; {hi:+.2f}], записей {nn}")
    return dict(cell=name, n=n, code_worse=code_worse, exact_worse=worse_x, ties=len(ties), tie_lt=tie_lt,
                tie_gt=tie_gt, tie_eq=tie_eq, dis_nontie=dis_nontie)


def main():
    t3 = (OM / "reports/m12_3_tables.md").read_text().splitlines()
    t4 = (OM / "reports/m12_4_tables.md").read_text().splitlines()
    res = []
    new3, new4 = [], []
    for N, ln in ((3, 9), (5, 10), (10, 11), (30, 12)):
        w, c = SEL[str(N)]["winner"], SEL[str(N)]["best_control"]
        dA, dB = my_dirs(f"M12/m12_3_n{N}_{w}", "fold*"), my_dirs(f"M12/m12_3_n{N}_{c}", "fold*")
        new3 += [os.path.getmtime(d / "predictions.csv") for d in dA + dB]
        row = t3[ln - 1]
        assert row.startswith(f"| {N} | {w} | {c} |"), row
        res.append(check_cell(f"M12-3 N={N}: {w} − {c} (m12_3_tables.md:{ln})", dA, dB,
                              T3.dirs(N, w, (0, 1, 2)), T3.dirs(N, c, (0, 1, 2)), LEVEL3 if N in (3, 5, 10) else 0.95,
                              row.split("|")[5].strip() + " … " + row.split("|")[9].strip()))
    dA, dB = my_dirs(T4.B["linear"], "*"), my_dirs(T4.B["none"], "*")
    assert all(p.parent.name.startswith("fold") for p in dA + dB)
    new4 += [os.path.getmtime(d / "predictions.csv") for d in dA + dB]
    row = t4[8]
    assert row.startswith("| линейная − без интерполяции |"), row
    res.append(check_cell("M12-4 ★: linear − none (m12_4_tables.md:9)", dA, dB, T4.dirs(T4.B["linear"]),
                          T4.dirs(T4.B["none"]), 0.99, row.split("|")[3].strip() + " … " + row.split("|")[5].strip()))
    mt3, mt4 = os.path.getmtime(OM / "reports/m12_3_tables.md"), os.path.getmtime(OM / "reports/m12_4_tables.md")
    print(f"\nвходы старше своих таблиц: M12-3 {'да' if max(new3) < mt3 else 'НЕТ'} "
          f"(новейший вход на {mt3 - max(new3):.0f} с раньше), M12-4 {'да' if max(new4) < mt4 else 'НЕТ'} "
          f"(на {mt4 - max(new4):.0f} с раньше)")
    print("\nИТОГ:", json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
