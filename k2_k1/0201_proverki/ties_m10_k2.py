"""0179 (к2): ничьи в «доле ухудшившихся» M10-0 / M10-4 (m10.py:enroll_summary 324–331, m10_4_videos.py:100).

Только чтение: per_signer из сохранённых json M10 и поля signer/role кэшей вывода (число тестовых записей исполнителя).
Ничего не пересчитывается заново (ни модели, ни регистрация). Запуск: CUDA_VISIBLE_DEVICES= nice -n 19 python ties_m10_k2.py
Точный счёт (m0, m0x, m4, m4s): значение строки = C / (60·q), q = n_s − k (R = 20 повторов × 3 затравки, в каждом
повторе один и тот же |Q| = q) ⇒ v·60q — целое; сравниваются целые. m4v: q_r разные по повторам — только допуск.
"""
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

B = (Path.home() / "uzsign")
OM, UZ = B / "osnovnaya_model", B / "uzsign_ai_v2"
sys.path.insert(0, str(OM / "scripts"))
import m10  # noqa: E402  (только enroll_summary/boot для сверки печати; m10 сам ставит CUDA_VISIBLE_DEVICES="")

KS, R, NSEED = (1, 3, 5, 10), 20, 3
TOL_INT = 1e-6     # |v·60q − целое| — проверка модели счёта
TOL_TIE = 1e-12    # допуск ничьей: ≫ ошибки float (≤ ~1e-14), ≪ min ненулевой разности 1/(60·q_max)
CODES = json.loads((UZ / "data/signer_codes.local.json").read_text())["signers"]


def caches(ds, cond="uzsl_loso_sb_ft_a1"):
    c = OM / "runs/M10/cache"
    if ds == "slovo":
        return {f"fold{i}": [c / f"M3/slovo_a_ema/fold{i}_seed0.npz", c / f"M7/slovo_a_ema/fold{i}_seed1.npz",
                             c / f"M7/slovo_a_ema/fold{i}_seed2.npz"] for i in range(1, 6)}
    if ds == "bukva":
        return {f"fold{i}": [c / f"M7/bukva_a_ema/fold{i}_seed{s}.npz" for s in range(3)] for i in range(1, 6)}
    folds = sorted(json.loads((UZ / "splits/uzsl_loso.json").read_text())["folds"])
    return {f: [UZ / f"runs/M10/cache/V2/{cond}/{f}_seed{k}.npz" for k in range(3)] for f in folds if f != "other"}


def n_test(ds, cond="uzsl_loso_sb_ft_a1"):
    """signer → n тестовых записей; assert: ровно 3 модели (затравки) на исполнителя, n одинаково."""
    seen = {}
    for f, ps in caches(ds, cond).items():
        for p in ps:
            d = np.load(p)
            sg = d["signer"][d["role"] == "test"]
            u, cnt = np.unique(sg, return_counts=True)
            for s, n in zip(u.tolist(), cnt.tolist()):
                seen.setdefault(s, []).append((f, int(n)))
    for s, v in seen.items():
        assert len(v) == NSEED and len({n for _, n in v}) == 1 and len({f for f, _ in v}) == 1, ("не 3 одинаковых", len(v))
    return {s: v[0][1] for s, v in seen.items()}


def lab(ds, s):
    return CODES[s] if ds.startswith("uzsl") else None


def enroll_cells(name, js, ds, ntest, stars):
    per = js["per_signer"]
    sm = js["summary"]["enroll"] if "enroll" in js["summary"] else js["summary"]
    re = m10.enroll_summary(per, stars)   # печать кода на тех же per_signer — сверка
    out, worst_int_err, qmax = [], 0.0, 0
    for k in KS:
        sg = [s for s in per if str(k) in per[s]]
        if not sg:
            continue
        P = [per[s][str(k)] for s in sg]
        for meth in sorted({r.rsplit("_", 1)[0] for r in P[0] if r.endswith("_own")}):
            base = "ncm_none" if meth.startswith("ncm") else f"{meth}_none" if meth.startswith("ridge") else "none"
            own = np.array([p[f"{meth}_own"] for p in P])
            none = np.array([p[base] for p in P])
            d = own - none
            code_n = int((d < 0).sum())
            st = sm[str(k)][meth]
            assert st["worse_frac"] == float((d < 0).mean()) == re[k][meth]["worse_frac"], (name, k, meth)
            assert st["verdict"] == re[k][meth]["verdict"] and st["d_own"] == re[k][meth]["d_own"], (name, k, meth)
            ex_worse, ex_tie, tie_as_worse, tie_float_pos, tol_worse, tiny, mind = 0, 0, [], 0, 0, 0, None
            for s, o, z, dd in zip(sg, own, none, d):
                q = ntest[s] - k
                qmax = max(qmax, q)
                D = NSEED * R * q
                oi, zi = round(o * D), round(z * D)
                worst_int_err = max(worst_int_err, abs(o * D - oi), abs(z * D - zi))
                assert abs(o * D - oi) < TOL_INT and abs(z * D - zi) < TOL_INT, (name, k, meth)
                ex = Fraction(oi - zi, D)            # точная Δ_own
                ex_worse += ex < 0
                if ex == 0:
                    ex_tie += 1
                    if dd < 0:
                        tie_as_worse.append((lab(ds, s), float(dd)))
                    elif dd > 0:
                        tie_float_pos += 1
                else:
                    mind = abs(ex) if mind is None else min(mind, abs(ex))
                    assert (ex < 0) == (dd < 0), "знак float ≠ точному при ненулевой Δ"
                tol_worse += dd < -TOL_TIE
                tiny += 0 < abs(dd) <= TOL_TIE
            assert tol_worse == ex_worse
            n = len(sg)
            out.append(dict(file=name, k=k, meth=meth, star=st["star"], n=n, code=code_n, exact=int(ex_worse),
                            ties=ex_tie, ties_float_neg=len(tie_as_worse), ties_float_pos=tie_float_pos,
                            tiny_nonzero_float=tiny, min_nonzero=float(mind) if mind is not None else None,
                            tie_list=tie_as_worse, verdict=st["verdict"],
                            lo_own=st["d_own"]["lo"], lo_pl=st["d_pl"]["lo"],
                            verdict_exact=("принят" if st["d_own"]["lo"] > 0 and st["d_pl"]["lo"] > 0
                                           and ex_worse / n <= 0.10 else "не принят")))
    return out, worst_int_err, qmax


def video_cells(name, js):
    per, sm = js["per_signer"], js["summary"]
    sg = sorted(per)
    out = []
    for meth, base in (("rc", "none"), ("ncmT", "ncm_none"), ("ridgeT", "ridgeT_none")):
        own = np.array([per[s][f"{meth}_own"] for s in sg])
        none = np.array([per[s][base] for s in sg])
        d = own - none
        assert sm[meth]["worse_frac"] == float((d < 0).mean())
        nz = np.abs(d[d != 0])
        out.append(dict(file=name, meth=meth, n=len(sg), code=int((d < 0).sum()), exact_zero=int((d == 0).sum()),
                        tiny_nonzero=int(((np.abs(d) <= TOL_TIE) & (d != 0)).sum()), tol_worse=int((d < -TOL_TIE).sum()),
                        min_nonzero=float(nz.min()) if len(nz) else None,
                        signers_neg=[(CODES[s], float(x)) for s, x in zip(sg, d) if x < 0]))
    return out


if __name__ == "__main__":
    rows, info = [], []
    nt = {"slovo": n_test("slovo"), "bukva": n_test("bukva"), "uzsl": n_test("uzsl"),
          "uzsl_slgcn": n_test("uzsl", "uzsl_loso_sb_ft_slgcn_orig")}
    for ds, v in nt.items():
        info.append(f"{ds}: исполнителей с тестом {len(v)}, n_test min/max {min(v.values())}/{max(v.values())}")
    files = [("m0/bukva", OM / "runs/M10/m0/bukva.json", "bukva", ["rc"]),
             ("m0/slovo", OM / "runs/M10/m0/slovo.json", "slovo", ["rc"]),
             ("m0x/bukva", OM / "runs/M10/m0x/bukva.json", "bukva", []),
             ("m0x/slovo", OM / "runs/M10/m0x/slovo.json", "slovo", []),
             ("m4/uzsl_A1", UZ / "runs/M10/m4/uzsl_A1.json", "uzsl", ["rc", "ncmT", "ridgeT"]),
             ("m4_slgcn/uzsl_SLGCN", OM / "runs/M10/m4_slgcn/uzsl_SLGCN.json", "uzsl_slgcn", ["rc", "ncmT", "ridgeT"])]
    for name, p, ds, stars in files:
        js = json.loads(p.read_text())
        assert set(js["per_signer"]) <= set(nt[ds]), name
        r, err, qmax = enroll_cells(name, js, ds, nt[ds], stars)
        rows += r
        info.append(f"{name}: max |v·60q − целое| = {err:.2e}; q_max = {qmax}; 1/(60·q_max) = {1 / (60 * qmax):.2e}")
    # m0 против m0x (методы 1–3): побитово ли равны per_signer
    for ds in ("bukva", "slovo"):
        a = json.loads((OM / f"runs/M10/m0/{ds}.json").read_text())["per_signer"]
        b = json.loads((OM / f"runs/M10/m0x/{ds}.json").read_text())["per_signer"]
        tot = neq = 0
        for s, kk in a.items():
            for k, rr in kk.items():
                for row, v in rr.items():
                    tot += 1
                    neq += not (v == b[s][k][row] or (v != v and b[s][k][row] != b[s][k][row]))
        info.append(f"m0 vs m0x {ds}: значений {tot}, не равны побитово {neq}")
    vrows = []
    for name, p in (("m4v/uzsl_A1", UZ / "runs/M10/m4v/uzsl_A1.json"),
                    ("m4_slgcn/m4v_uzsl_SLGCN", OM / "runs/M10/m4_slgcn/m4v_uzsl_SLGCN.json")):
        vrows += video_cells(name, json.loads(p.read_text()))

    print("\n".join(info))
    print("\n# enroll_summary: все ячейки (код = печать m10.py; точно = целые v·60q)")
    print("file | k | meth | ★ | n | код d<0 | точно <0 | ничьих | ничьих с float<0 | ничьих с float>0 | 0<|d|≤1e-12 | min |Δ|≠0 | вердикт код → точно")
    ch = 0
    for r in rows:
        mark = "  <-- МЕНЯЕТСЯ" if r["code"] != r["exact"] else ""
        ch += r["code"] != r["exact"]
        print(f"{r['file']} | {r['k']} | {r['meth']} | {'★' if r['star'] else ''} | {r['n']} | {r['code']} | {r['exact']} | "
              f"{r['ties']} | {r['ties_float_neg']} | {r['ties_float_pos']} | {r['tiny_nonzero_float']} | "
              f"{r['min_nonzero']:.3e} | {r['verdict']} → {r['verdict_exact']}{mark}"
              + (f" | ничьи→«хуже»: {r['tie_list']}" if r["tie_list"] and r["file"].startswith("m4") else ""))
    print(f"ячеек: {len(rows)}; π меняется в {ch}")
    print("\n# ★-ячейки (k = 10): lo ДИ, вердикт")
    for r in rows:
        if r["star"]:
            print(f"{r['file']} {r['meth']}: n {r['n']}, код {r['code']}/{r['n']} = {r['code'] / r['n']:.4f}, точно {r['exact']}/{r['n']}, "
                  f"ничьих {r['ties']}, lo Δ_own {r['lo_own']:+.6f}, lo Δ_pl {r['lo_pl']:+.6f}; {r['verdict']} → {r['verdict_exact']}")
    print("\n# m4v (разные видео; q_r разные по повторам — точный счёт по json невозможен, только допуск 1e-12)")
    for r in vrows:
        print(f"{r['file']} {r['meth']}: n {r['n']}, код d<0 {r['code']}, d<−1e-12 {r['tol_worse']}, d==0.0 {r['exact_zero']}, "
              f"0<|d|≤1e-12 {r['tiny_nonzero']}, min |d|≠0 {r['min_nonzero']:.3e}; d<0: {r['signers_neg']}")
