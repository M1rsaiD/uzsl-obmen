"""sweep-ok: other (S06, S10), 682 класса, записи теста; П18 строки предрега. Только чтение (из npz — только поле classes)."""
import csv, gzip, json, re
import numpy as np
from v_common import OM, EXP, TUR, PREREG, out, _C
p = EXP / "vectors/summary/UzSL/Sohn/single/1/native/transfer.csv.gz"
rows = list(csv.DictReader(gzip.open(p, "rt", encoding="utf-8")))
out("UzSL вектор: записей", len(rows), "| other:", sum(r["signer"] == "other" for r in rows), "| исполнителей вне other:", len({r["signer"] for r in rows} - {"other"}))
sp = json.load(open(OM.parent / "uzsign_ai_v2/splits/uzsl_loso.json"))
folds = sp.get("folds", sp)
oth = None
if isinstance(folds, dict) and "other" in folds:
    oth = folds["other"]
elif isinstance(folds, list):
    oth = next((f for f in folds if f.get("name") == "other" or f.get("fold") == "other"), None)
txt = json.dumps(oth, ensure_ascii=False) if oth is not None else ""
codes = sorted({v for k, v in _C["signers"].items() if k in txt})
out("фолд other: S-коды", codes, "| ключи файла разбиения:", list(sp)[:5] if isinstance(sp, dict) else type(sp))
npz = sorted((TUR / "preds/UzSL/Sohn/native/transfer").glob("*.npz"))[0]
z = np.load(npz, allow_pickle=False)
out("классов в голове (поле classes одного npz корпуса):", len(z["classes"]))
for i, l in enumerate(PREREG, 1):
    if l.startswith("**П18.") or "при любом результате" in l:
        out(f"8603d29:{i}", l[:200])
