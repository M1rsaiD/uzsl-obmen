"""0179, независимая сверка части M10-4 (вопрос к1 0178 разд. 3): ничьи d_s = 0 и «доля ухудшившихся».
Свой код; ties_m10_k2.py / details_k2.py и модуль m10 НЕ импортируются. Только чтение: json результатов,
поля signer/role кэшей (без z/logits), тексты скриптов. ЦП. Печать — только S-коды.

python verify_M10_4.py > verify_M10_4.out
"""
import json
import subprocess
from collections import Counter, defaultdict
from fractions import Fraction
from math import gcd
from pathlib import Path

import numpy as np

U = (Path.home() / "uzsign")
OM, UZ = U / "osnovnaya_model", U / "uzsign_ai_v2"
CODE = json.loads((UZ / "data/signer_codes.local.json").read_text())["signers"]
KS, R, NSEED = (1, 3, 5, 10), 20, 3
TOL = 1e-12  # ≪ 1/(60·q_max) ≈ 1.5e-5 (наименьшая ненулевая разность) и ≫ ошибки float (≈ 1e-14, считается ниже)
STAR = ("rc", "ncmT", "ridgeT")
RUNS = {"A1": (UZ / "runs/M10/m4/uzsl_A1.json", "uzsl_loso_sb_ft_a1"),
        "SL-GCN": (OM / "runs/M10/m4_slgcn/uzsl_SLGCN.json", "uzsl_loso_sb_ft_slgcn_orig")}
VIDS = {"A1": UZ / "runs/M10/m4v/uzsl_A1.json", "SL-GCN": OM / "runs/M10/m4_slgcn/m4v_uzsl_SLGCN.json"}
c = lambda s: CODE[s]


def where(path: Path, needles: list[str], text: str | None = None):
    lines = (text if text is not None else path.read_text()).splitlines()
    for nd in needles:
        hits = [i + 1 for i, l in enumerate(lines) if nd in l]
        assert hits, (path.name, nd)
        print(f"  {path.name}:{','.join(map(str, hits))}: {nd}")


# ---------------------------------------------------------------- 0. код (HEAD и коммиты, на которых посчитаны json)
print("=== 0. Код: где считается «ухудшение» (HEAD; те же строки — в 8166f38 (m4, 04.11 08:24) и fd78309 (m4s, 16:19))")
need = ["KS, R = (1, 3, 5, 10), 20", "perm = g.permutation(n)", "return perm[:k], perm[k:]", "if len(ix) < k + 5:",
        "hit = pred == yq", "acc[name].append(hit.mean())", "out[s][k] = {kk: float(np.nanmean(v))",
        "per[s][k][row].append(v)", "{row: float(np.nanmean(v))",
        'base = "ncm_none" if meth.startswith("ncm") else f"{meth}_none" if meth.startswith("ridge") else "none"',
        "d_own, d_pl = own - none, own - pl", '"worse_frac": float((d_own < 0).mean())', 'r["worse_frac"] <= 0.10',
        'if uz and f == "other":']
where(OM / "scripts/m10.py", need)
for rev in ("8166f38", "fd78309"):
    t = subprocess.run(["git", "-C", str(OM), "show", f"{rev}:scripts/m10.py"], capture_output=True, text=True, check=True).stdout
    assert all(nd in t for nd in need), (rev, [nd for nd in need if nd not in t])
    print(f"  {rev}: все {len(need)} строк есть")
where(OM / "scripts/m10_4_videos.py", ["(pool if sum(map(len, pool)) < K else rest).append(sel)", 'acc["n_q"].append(len(Q))',
                                        'acc["none"].append((d["logits"][Q].argmax(1) == yq).mean())',
                                        "per[s][kk].append(float(np.mean(v)))", "{kk: float(np.mean(v)) for kk, v in rows.items()}",
                                        '"worse_frac": float((own - none < 0).mean())'])
where(OM / "scripts/m10_tables.py", ["{100 * r['worse_frac']:.1f} %", "{r['verdict'] if r['star'] else '—'}"])

# ---------------------------------------------------------------- 1. n теста по кэшам (только signer, role)
folds = sorted(json.loads((UZ / "splits/uzsl_loso.json").read_text())["folds"])
NT = {}
print("\n=== 1. n теста исполнителя по кэшам (signer/role; фолд 'other' вне, как в m10.py)")
for name, (_, cond) in RUNS.items():
    occ = defaultdict(list)
    for f in folds:
        if f == "other":
            continue
        for k in range(NSEED):
            z = np.load(UZ / f"runs/M10/cache/V2/{cond}/{f}_seed{k}.npz")
            for s, n in Counter(z["signer"][z["role"] == "test"].tolist()).items():
                occ[s].append((f, k, n))
    for s, v in occ.items():
        assert len({f for f, _, _ in v}) == 1 and len(v) == NSEED and len({n for *_, n in v}) == 1, (name, c(s), v)
    NT[name] = {s: v[0][2] for s, v in occ.items()}
    print(f"  {name}: {len(occ)} исп.; каждый — в тесте ровно 1 фолда × 3 затравки, n одинаков:",
          {c(s): NT[name][s] for s in sorted(occ, key=c)})
assert NT["A1"] == NT["SL-GCN"]

# ---------------------------------------------------------------- 2. n только из json (без кэшей): v·60(n−k) — целые
print("\n=== 2. Знаменатель из самих json: при каком n все значения ×60(n−k) целые (|откл.| < 1e-6), n = 15…5000")
PS = {name: json.loads(p.read_text()) for name, (p, _) in RUNS.items()}
base_rows = lambda rows: [r for r in rows if "@" not in r and r != "n_reg"]
for name, js in PS.items():
    found = {}
    for s, kk in js["per_signer"].items():
        ns = np.arange(15, 5001)
        ok = np.ones(len(ns), bool)
        for k, rows in kk.items():
            v = np.array([rows[r] for r in base_rows(rows)])
            x = v[None, :] * (60 * (ns[:, None] - int(k)))
            ok &= (np.abs(x - np.round(x)) < 1e-6).all(1)
        found[c(s)] = ns[ok].tolist()
        assert ns[ok].tolist() == [NT[name][s]], (name, c(s), ns[ok][:5])
    print(f"  {name}: единственный n у каждого исп. и он = n по кэшу: {found}")

# ---------------------------------------------------------------- 3. точные дроби и счёт по ячейкам
print("\n=== 3. Точно: значение = C/(60q), q = n − k; ячейки summary (k × метод), π float (код) против π точно")
EX = {}
for name, js in PS.items():
    per, summ = js["per_signer"], js["summary"]
    sg = list(per)  # порядок как в enroll_summary (порядок ключей per_signer)
    maxdev = maxerr = 0.0
    Cnt = {}
    for s in sg:
        for k, rows in per[s].items():
            q = NT[name][s] - int(k)
            for r in base_rows(rows):
                x = rows[r] * 60 * q
                C = int(round(x))
                maxdev = max(maxdev, abs(x - C))
                maxerr = max(maxerr, abs(float(Fraction(rows[r]) - Fraction(C, 60 * q))))
                Cnt[s, k, r] = (C, 60 * q)
    EX[name] = Cnt
    print(f"  {name}: max |v·60q − C| = {maxdev:.2e}; max |v − C/(60q)| (точно, Fraction) = {maxerr:.2e}; "
          f"q_max = {max(NT[name].values()) - 1}, 1/(60 q_max) = {1 / (60 * (max(NT[name].values()) - 1)):.3e}")
    print(f"  {'k':>2} {'метод':7} ★  n  π_float(код)  π_json  π_точно  π_tol  ничьи(всего/float<0/=0/>0)")
    for k, rows in summ.items():
        for meth, rr in rows.items():
            b = "ncm_none" if meth.startswith("ncm") else f"{meth}_none" if meth.startswith("ridge") else "none"
            own = np.array([per[s][k][f"{meth}_own"] for s in sg])
            base = np.array([per[s][k][b] for s in sg])
            d = own - base
            assert float((d < 0).mean()) == rr["worse_frac"] and rr["n_signers"] == len(sg), (name, k, meth)
            Co = np.array([Cnt[s, k, f"{meth}_own"][0] for s in sg])
            Cb = np.array([Cnt[s, k, b][0] for s in sg])
            tie = Co == Cb
            fw, xw, tw = int((d < 0).sum()), int((Co < Cb).sum()), int((d < -TOL).sum())
            assert tw == xw, (name, k, meth)
            flag = "  <<< π меняется" if fw != xw else ""
            print(f"  {k:>2} {meth:7} {'★' if rr['star'] else ' '} {len(sg):2}  {fw:2}/{len(sg)}  {rr['worse_frac']:.2f}  "
                  f"{xw:2}/{len(sg)}  {tw:2}/{len(sg)}  {tie.sum()}/{(tie & (d < 0)).sum()}/{(tie & (d == 0)).sum()}/"
                  f"{(tie & (d > 0)).sum()}{flag}")
            for s in np.array(sg)[tie & (d != 0)]:
                (C1, L), (C2, _) = Cnt[s, k, f"{meth}_own"], Cnt[s, k, b]
                print(f"      ничья {c(s)}: own = {per[s][k][f'{meth}_own']!r}, base = {per[s][k][b]!r}, "
                      f"d_float = {per[s][k][f'{meth}_own'] - per[s][k][b]:.3g}; точно {C1}/{L} − {C2}/{L} = 0")
            if fw != xw:
                lo_o, lo_p = rr["d_own"]["lo"], rr["d_pl"]["lo"]
                v_ex = "принят" if lo_o > 0 and lo_p > 0 and xw / len(sg) <= 0.10 else "не принят"
                print(f"      вердикт json: {rr['verdict']} (★ = {rr['star']}; ДИ {rr['d_own']['ci']}); lo Δ_own = {lo_o:+.5f}, "
                      f"lo Δ_pl = {lo_p:+.5f}; с точным π {xw}/{len(sg)} → {v_ex}")

# ---------------------------------------------------------------- 4. ★ (k = 10): по исполнителям, точные Δ
print("\n=== 4. ★ k = 10 (rc, ncmT, ridgeT): точные Δ_own = (C_own − C_base)/(60q) по исполнителям; lo ДИ")
for name, js in PS.items():
    per, summ = js["per_signer"], js["summary"]
    for meth in STAR:
        rr = summ["10"][meth]
        assert rr["star"]
        b = "ncm_none" if meth.startswith("ncm") else f"{meth}_none" if meth.startswith("ridge") else "none"
        cells = []
        for s in sorted(per, key=c):
            (Co, L), (Cb, _) = EX[name][s, "10", f"{meth}_own"], EX[name][s, "10", b]
            cells.append((c(s), Co - Cb, L))
        worse = [(s, dn, L) for s, dn, L in cells if dn < 0]
        nz = min((abs(Fraction(dn, L)), s, dn, L) for s, dn, L in cells if dn)
        print(f"  {name} {meth}: ухудш. точно {len(worse)}/10, ничьих {sum(dn == 0 for _, dn, _ in cells)}; json π = {rr['worse_frac']}, "
              f"вердикт {rr['verdict']}; lo Δ_own = {rr['d_own']['lo']:+.6f}, lo Δ_pl = {rr['d_pl']['lo']:+.6f}")
        print(f"     ухудшения: " + "; ".join(f"{s} {dn}/{L} = {100 * dn / L:+.4f} п. п." for s, dn, L in worse))
        print(f"     наименьшее ненулевое |Δ|: {nz[1]} {nz[2]}/{nz[3]} = {100 * nz[2] / nz[3]:+.4f} п. п.")
    lo = [abs(summ["10"][m][x]["lo"]) for m in STAR for x in ("d_own", "d_pl")]
    print(f"  {name}: min |lo| по 3 строкам ★ (Δ_own, Δ_pl) = {min(lo):.2e}")

# ---------------------------------------------------------------- 5. тождества строк (перенос w = 1, λ = 1e-4)
print("\n=== 5. Перенесённые параметры и совпадение строк")
for name, js in PS.items():
    T = js["selection"]["transferred"]
    same = all(js["per_signer"][s][k][f"{a}_{x}"] == js["per_signer"][s][k][f"{b}_{x}"]
               for s in js["per_signer"] for k in js["per_signer"][s] for a, b, xs in (("ncm1", "ncmT", ("own", "pl")),
                                                                                    ("ridge1", "ridgeT", ("own", "pl", "none"))) for x in xs)
    print(f"  {name}: transferred = {T}; ncm1 ≡ ncmT и ridge1 ≡ ridgeT побитово во всех исп. и k: {same}")

# ---------------------------------------------------------------- 6. m4v (разные видео): q_r меняется по повторам
print("\n=== 6. m4v (справочно): d = own − base по исполнителям")
for name, p in VIDS.items():
    js = json.loads(p.read_text())
    per, sm = js["per_signer"], js["summary"]
    sg = list(per)
    for meth, b in (("rc", "none"), ("ncmT", "ncm_none"), ("ridgeT", "ridgeT_none")):
        d = np.array([per[s][f"{meth}_own"] - per[s][b] for s in sg])
        assert float((d < 0).mean()) == sm[meth]["worse_frac"]
        nz = np.abs(d[d != 0])
        print(f"  {name} {meth}: d<0 {int((d < 0).sum())}/10 (json {sm[meth]['worse_frac']}); min |d|≠0 = {nz.min():.3g}; "
              f"d = 0.0: {[c(s) for s in np.array(sg)[d == 0]]}")
    # d = 0.0 — только у исполнителя с 2 видео: q_r ∈ {a, n − a}; общий знаменатель 60·lcm(a, n − a)
    for s in sg:
        if sm["videos_per_signer"][s] != 2:
            continue
        n, nq = NT[name][s], per[s]["n_q"]
        assert per[s]["n_rep"] == 20.0
        tot = round(nq * 20)
        cands = []
        for a in range(10, n - 4):
            b2 = n - a
            for na in range(0, 21):
                if na * a + (20 - na) * b2 == tot:
                    L = 60 * (a * b2 // gcd(a, b2))
                    rows = [v for kk, v in per[s].items() if kk not in ("n_q", "n_rep", "reg_share")]
                    x = np.array(rows) * L
                    if (np.abs(x - np.round(x)) < 1e-6).all():
                        cands.append((a, b2, na, L))
        print(f"  {name} {c(s)}: 2 видео, n = {n}, Σ_r q_r = {tot}; варианты (a, b, повторов с a, L = 60·НОК), где все "
              f"значения ×L целые: {cands}; 1/L_max = {1 / max(L for *_, L in cands):.2e}")
        for meth, b in (("ncmT", "ncm_none"), ("ridgeT", "ridgeT_none"), ("rc", "none")):
            for a, b2, na, L in cands:
                No, Nb = round(per[s][f"{meth}_own"] * L), round(per[s][b] * L)
                print(f"     {meth}: при L = {L}: own·L = {No}, base·L = {Nb}, точная разность {No - Nb}/{L}; d_float = "
                      f"{per[s][f'{meth}_own'] - per[s][b]:.3g}")

# ---------------------------------------------------------------- 7. бутстреп (своя копия формулы m10.py:79–85) и вердикты
print("\n=== 7. ДИ и вердикт: своя копия boot (m10.py:79–85) — сверка с json во всех ячейках; ДИ при точной ничьей (d = 0)")


def boot(v, ci, seed=20261103, nb=10_000):
    v = np.asarray(v, float)
    m = v[np.random.default_rng(seed).integers(0, len(v), (nb, len(v)))].mean(1)
    return float(v.mean()), float(np.quantile(m, (1 - ci) / 2)), float(np.quantile(m, 1 - (1 - ci) / 2))


for name, js in PS.items():
    per, summ = js["per_signer"], js["summary"]
    sg, nbad = list(per), 0
    for k, rows in summ.items():
        for meth, rr in rows.items():
            b = "ncm_none" if meth.startswith("ncm") else f"{meth}_none" if meth.startswith("ridge") else "none"
            own, base, pl = (np.array([per[s][k][x] for s in sg]) for x in (f"{meth}_own", b, f"{meth}_pl"))
            ci = rr["d_own"]["ci"]
            bo, bp = boot(own - base, ci), boot(own - pl, ci)
            ok = (bo == (rr["d_own"]["mean"], rr["d_own"]["lo"], rr["d_own"]["hi"]) and
                  bp == (rr["d_pl"]["mean"], rr["d_pl"]["lo"], rr["d_pl"]["hi"]))
            v = "принят" if bo[1] > 0 and bp[1] > 0 and float((own - base < 0).mean()) <= 0.10 else "не принят"
            nbad += (not ok) or v != rr["verdict"]
            Co = np.array([EX[name][s, k, f"{meth}_own"][0] for s in sg])
            Cb = np.array([EX[name][s, k, b][0] for s in sg])
            if ((Co == Cb) & (own - base != 0)).any():
                dx = np.where(Co == Cb, 0.0, own - base)
                bx = boot(dx, ci)
                print(f"  {name} k={k} {meth}: ДИ json lo/hi = {rr['d_own']['lo']!r} / {rr['d_own']['hi']!r}; "
                      f"при d_ничья = 0: {bx[1]!r} / {bx[2]!r}")
    print(f"  {name}: 28 ячеек, mean/lo/hi Δ_own и Δ_pl и вердикт — побитово как в json; расхождений: {nbad}")

# ---------------------------------------------------------------- 8. «одно предсказание» в ★ ridgeT
print("\n=== 8. Ухудшения на 1 ответ в ★ ridgeT: числа верных ответов (сумма по 20 повторам × 3 затравкам)")
for name, s0 in (("A1", "S05"), ("SL-GCN", "S07")):
    s = next(x for x in PS[name]["per_signer"] if c(x) == s0)
    (Co, L), (Cb, _) = EX[name][s, "10", "ridgeT_own"], EX[name][s, "10", "ridgeT_none"]
    print(f"  {name} {s0}: own {Co}/{L}, base {Cb}/{L} (q = {L // 60}, 60 оценок по q записей) → чистая разность {Co - Cb} "
          f"верный ответ; сколько ответов поменялось в каждую сторону — из json не восстановить")

# ---------------------------------------------------------------- 9. с чем сравнивается: база = тот же метод без регистрации
print("\n=== 9. База Δ_own по методу (m10.py:319; M10_prereg_0.md:20 «один тип головы с регистрацией и без неё»), k = 10")
for name, js in PS.items():
    sm = js["summary"]["10"]
    print(f"  {name}: top-1 базы — rc (голова модели) {100 * sm['rc']['top1_none']:.2f}; ncmT (NCM без регистрации) "
          f"{100 * sm['ncmT']['top1_none']:.2f}; ridgeT (ридж без регистрации) {100 * sm['ridgeT']['top1_none']:.2f}")
    per = js["per_signer"]
    for meth in ("ncmT", "ridgeT"):
        Co = np.array([EX[name][s, "10", f"{meth}_own"][0] for s in per])
        Ch = np.array([EX[name][s, "10", "none"][0] for s in per])
        print(f"     справочно, точно: {meth}_own против головы модели (none): хуже у {(Co < Ch).sum()}/10, ничьих {(Co == Ch).sum()}")

# ---------------------------------------------------------------- 10. перепись ничьих M10-4 (кто, d в ulp) и порог
print("\n=== 10. Все точные ничьи m4/m4s: исполнитель, d_float в ulp значения; порог 1/10 ≤ 0.10 во float")
for name, js in PS.items():
    per = js["per_signer"]
    for k, rows in js["summary"].items():
        for meth in rows:
            b = "ncm_none" if meth.startswith("ncm") else f"{meth}_none" if meth.startswith("ridge") else "none"
            for s in per:
                if EX[name][s, k, f"{meth}_own"][0] == EX[name][s, k, b][0]:
                    o, bb = per[s][k][f"{meth}_own"], per[s][k][b]
                    print(f"  {name} k={k} {meth}: {c(s)} C = {EX[name][s, k, b][0]}/{EX[name][s, k, b][1]}, "
                          f"d_float = {o - bb:.3g} = {(o - bb) / np.spacing(bb):+.0f} ulp")
print("  float(mean([1,0,…,0])) == 0.10:", float(np.array([True] + [False] * 9).mean()) == 0.10)
