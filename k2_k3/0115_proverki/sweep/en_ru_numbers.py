"""Сверка чисел в новых строках EN и RU статьи v2.5 (diff f36e0f0..b72fdd9). Только чтение."""
import re, subprocess
from collections import Counter
from pathlib import Path
OB = Path.home() / 'uzsign/_k2/obmen'
def added(lang):
    d = subprocess.run(['git', '-C', str(OB), 'diff', 'f36e0f0', 'b72fdd9', '--', f'stat1/src/{lang}'], capture_output=True, text=True).stdout
    return [l[1:] for l in d.splitlines() if l.startswith('+') and not l.startswith('+++') and l[1:].strip()]
def nums(s, ru):
    s = s.replace(' ', '').replace(' ', '').replace('\xa0', ' ').replace('−', '-')
    s = re.sub(r'\[@[^\]]+\]', '', s)
    if ru: s = re.sub(r'(\d),(\d)', r'\1.\2', s)
    else: s = re.sub(r'(\d),(\d{3})', r'\1\2', s)
    s = re.sub(r'(\d) (\d{3})', r'\1\2', s)
    return Counter(re.findall(r'\d+(?:\.\d+)?', s))
E, R = added('en'), added('ru')
print('строк EN', len(E), 'RU', len(R))
for i, (e, r) in enumerate(zip(E, R)):
    ne, nr = nums(e, False), nums(r, True)
    if ne != nr:
        print(f'--- строка {i}: только EN {dict(ne - nr)} | только RU {dict(nr - ne)}\n    EN: {e[:110]}\n    RU: {r[:110]}')
