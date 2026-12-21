#!/usr/bin/env python3
"""IJACSA: сколько страниц занимает основной текст (лимит журнала — 10 без таблиц, рисунков и литературы).
python3 -I tools/ijacsa_pages.py  → страницы: всего; основной текст; основной текст без приложений и концевых разделов."""
import re, shutil, subprocess, tempfile
from pathlib import Path
B = Path(__file__).resolve().parents[1] / 'build' / 'ijacsa'
t = (B / 'main.tex').read_text(encoding='utf-8')
def pages(tex):
    d = Path(tempfile.mkdtemp()); (d / 'main.tex').write_text(tex, encoding='utf-8')
    for f in ('refs.bib', 'IEEEtran.cls'): shutil.copy(B / f, d / f)
    subprocess.run(['latexmk', '-pdf', '-g', '-interaction=nonstopmode', 'main.tex'], cwd=d, capture_output=True)
    n = int(re.search(r'Pages:\s+(\d+)', subprocess.run(['pdfinfo', d / 'main.pdf'], capture_output=True, text=True).stdout).group(1))
    last = subprocess.run(['pdftotext', '-f', str(n), '-l', str(n), '-layout', d / 'main.pdf', '-'], capture_output=True, text=True).stdout
    return n, len([l for l in last.splitlines() if l.strip()])   # число страниц и непустых строк на последней
nofloat = re.sub(r'\\begin\{(table\*?|figure\*?)\}.*?\\end\{\1\}', '', t, flags=re.S).replace(r'\bibliography{refs}', '')
core = re.sub(r'\\section\*\{Appendix A.*?(?=\\section\*\{Supplementary Material\})', '', nofloat, flags=re.S)
body = re.sub(r'\\section\*\{Supplementary Material\}.*?(?=\\bibliographystyle)', '', core, flags=re.S)
print('всего страниц:', int(re.search(r'Pages:\s+(\d+)', subprocess.run(['pdfinfo', B / 'main.pdf'], capture_output=True, text=True).stdout).group(1)))
for name, x in (('текст без таблиц, рисунков, литературы', nofloat), ('то же без приложений', core), ('то же без приложений и концевых разделов', body)):
    n, l = pages(x); print(f'{name}: {n} стр. (на последней {l} строк)')
