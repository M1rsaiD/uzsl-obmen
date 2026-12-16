"""0179 (к2): подробности к ties_m10_k2.py — ничьи, засчитанные как «хуже», и точные Δ ухудшившихся в ★ M10-4 (k = 10).
Имена исполнителей Slovo/Bukva не печатаются; УзЖЯ — S-коды. Только чтение json и signer/role кэшей.
"""
import json
from fractions import Fraction

import numpy as np

from ties_m10_k2 import CODES, NSEED, OM, R, UZ, n_test

SETS = [("m0/slovo", OM / "runs/M10/m0/slovo.json", "slovo", None),
        ("m0x/bukva", OM / "runs/M10/m0x/bukva.json", "bukva", None),
        ("m4/uzsl_A1", UZ / "runs/M10/m4/uzsl_A1.json", "uzsl", "uzsl_loso_sb_ft_a1"),
        ("m4_slgcn/uzsl_SLGCN", OM / "runs/M10/m4_slgcn/uzsl_SLGCN.json", "uzsl", "uzsl_loso_sb_ft_slgcn_orig")]

for name, p, ds, cond in SETS:
    js = json.loads(p.read_text())
    per = js["per_signer"]
    sm = js["summary"]["enroll"] if "enroll" in js["summary"] else js["summary"]
    nt = n_test(ds, cond) if cond else n_test(ds)
    for k in (1, 3, 5, 10):
        sg = [s for s in per if str(k) in per[s]]
        P = [per[s][str(k)] for s in sg]
        for meth in sorted({r.rsplit("_", 1)[0] for r in P[0] if r.endswith("_own")}):
            base = "ncm_none" if meth.startswith("ncm") else f"{meth}_none" if meth.startswith("ridge") else "none"
            star = sm[str(k)][meth]["star"]
            for s, pp in zip(sg, P):
                o, z = pp[f"{meth}_own"], pp[base]
                q = nt[s] - k
                D = NSEED * R * q
                Co, Cz = round(o * D), round(z * D)
                lab = CODES[s] if ds == "uzsl" else "—"
                if Co == Cz and o - z < 0:
                    print(f"{name} k={k} {meth}: НИЧЬЯ → «хуже»: исп. {lab}, n_test {nt[s]}, q = {q}, D = 60q = {D}, "
                          f"C_own = C_base = {Co}, float own {o!r}, base {z!r}, d = {o - z!r}; "
                          f"сводка lo Δ_own {sm[str(k)][meth]['d_own']['lo']:+.6f}, lo Δ_pl {sm[str(k)][meth]['d_pl']['lo']:+.6f}")
                if star and ds == "uzsl" and Co < Cz:
                    ex = Fraction(Co - Cz, D)
                    print(f"{name} k={k} {meth} ★: хуже {lab}: Δ = ({Co} − {Cz})/{D} = {float(ex) * 100:+.4f} п. п. "
                          f"(float d = {o - z!r})")
