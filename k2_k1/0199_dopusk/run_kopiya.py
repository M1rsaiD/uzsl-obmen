"""Вариант «допуск в целых записях» (ветка turnir-tol e822b5a) в копии preds — официальные runs/TURNIR не трогаются."""
import os, sys, types
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
OM = Path.home() / "uzsign/osnovnaya_model"
sys.path.insert(0, str(OM / "scripts"))
src = (Path.home() / "uzsign/_k2/wt_e3/scripts/m10_cache.py").read_text(encoding="utf-8")  # исправленный допуск
mod = types.ModuleType("m10_cache"); mod.__file__ = str(OM / "scripts/m10_cache.py")
exec(compile(src, mod.__file__, "exec"), mod.__dict__); sys.modules["m10_cache"] = mod
import turnir_eval as te
te.OUT = Path.home() / "uzsign/_k2/fix_tol/TURNIR"; te.PRED = te.OUT / "preds"
assert te.frozen()
for c in te.C:
    if c["ds"] == "UzSL":
        te.export_cell(c, 16)
te.summary(0.99)
(te.OUT / "pairs.md").write_text(te.pairs_md(), encoding="utf-8")
(te.OUT / "e3.md").write_text(te.e3_md(), encoding="utf-8")
print("готово")
