# Печать ячеек ноутбука Sohn (публичный код MIT) с номерами строк: ячейка → строки source, выводы stream кратко.
import json, sys
from pathlib import Path
nb = json.loads((Path.home() / "uzsign/osnovnaya_model/third_party/sohn_islr/ISLR_1st_place_Hoyeol_Sohn.ipynb").read_text())
cells = nb["cells"]
want = [int(a) for a in sys.argv[1:]] if len(sys.argv) > 1 else range(len(cells))
for i in want:
    c = cells[i]
    src = "".join(c["source"]).splitlines()
    print(f"===== cell {i} ({c['cell_type']}), {len(src)} lines")
    for j, l in enumerate(src, 1):
        print(f"{j:4d}| {l}")
    for o in c.get("outputs", []):
        t = "".join(o.get("text", [])) if "text" in o else ""
        if t:
            lines = t.splitlines()
            print(f"----- output stream, {len(lines)} lines; first 3 / last 3:")
            for l in lines[:3] + (["..."] if len(lines) > 6 else []) + lines[-3:]:
                print("   >", l[:300])
