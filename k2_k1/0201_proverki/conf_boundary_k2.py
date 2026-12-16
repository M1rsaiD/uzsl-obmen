"""0179 (к2), побочная проверка: «недопокр.» M10-1/M10-2 (m10.py:495, 499, 506, 509: cov < thr, thr = 1 − α − 0.1 в float).
Порог в float: α = 0.1 → 0.8 (= 4/5 в ближайшем double), α = 0.2 → 0.7000000000000001 (> 7/10).
Ищу покрытия исполнителя на точной границе (|cov − (1 − α − 1/10)| < 1e-9) во всех сохранённых per_signer. Только чтение json.
"""
import json
from fractions import Fraction
from pathlib import Path

B = (Path.home() / "uzsign")
FILES = [B / "osnovnaya_model/runs/M10/m1/results.json", B / "osnovnaya_model/runs/M10/m2/results.json",
         B / "osnovnaya_model/runs/M10/m1a/results.json", B / "osnovnaya_model/runs/M10/m2a/results.json",
         B / "uzsign_ai_v2/runs/M10/m1/uzsl_A1.json"]


def walk(o, path, out):
    if isinstance(o, dict):
        if "per_signer" in o and isinstance(o["per_signer"], dict):
            out.append((path, o["per_signer"]))
        for k, v in o.items():
            if k != "per_signer":
                walk(v, path + [k], out)


for f in FILES:
    blocks = []
    walk(json.loads(f.read_text()), [], blocks)
    nval = near = 0
    hits = []
    for path, per in blocks:
        for key, ss in per.items():
            parts = key.split("|")
            try:
                al = Fraction(parts[1])
            except (IndexError, ValueError):
                continue
            thr_exact, thr_float = 1 - al - Fraction(1, 10), 1 - float(parts[1]) - 0.1
            for s, v in ss.items():
                for kk, x in v.items():
                    if kk.endswith("_cov") and isinstance(x, float):
                        nval += 1
                        if abs(x - float(thr_exact)) < 1e-9:
                            near += 1
                            hits.append(("/".join(path), key, kk, x, x < thr_float))
    print(f.relative_to(B), f"блоков per_signer {len(blocks)}, значений cov {nval}, на границе (±1e-9) {near}")
    for h in hits[:20]:
        print("   ", h)
