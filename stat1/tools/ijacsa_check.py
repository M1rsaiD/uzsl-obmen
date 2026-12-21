#!/usr/bin/env python3
"""IJACSA-версия против поданной v2.6.6 (src/en): ни одно число не должно появиться заново.
python3 -I tools/ijacsa_check.py → новые числовые токены (ожидаются только даты и версии моделей ИИ) и перечень убранных."""
import re, glob
def toks(lang):
    t = ''.join(open(p, encoding='utf-8').read() for p in sorted(glob.glob(f'src/{lang}/*.md')))
    t = re.sub(r'\[@[^\]]*\]', '', t)               # ключи ссылок
    return t, re.findall(r'(?<![\w.])[+−-]?\d[\d,]*(?:\.\d+)?', t)
te, e = toks('en'); ti, i = toks('ijacsa')
E, I = set(e), set(i)
new = sorted(I - E); gone = sorted(E - I)
print('чисел в v2.6.6:', len(e), '| в версии IJACSA:', len(i))
print('НОВЫЕ токены (нет в v2.6.6):', new)
for n in new:
    for m in re.finditer(r'(?<![\w.])' + re.escape(n) + r'(?![\d])', ti): print('   ', n, '::', ti[max(0, m.start() - 60):m.end() + 40].replace('\n', ' ')); break
print('убраны из текста (были только в сокращённых местах):', len(gone), gone)
