#!/usr/bin/env python3
"""к3 0085: сравнить два numbers.json (0001 и раскладка выпуска). python3 -I sravnit_numbers_k3.py a.json b.json"""
import json, math, sys
a, b = (json.load(open(x)) for x in sys.argv[1:3]); diffs = []
def walk(x, y, p):
    if isinstance(x, dict):
        for k in sorted(set(x) | set(y), key=str):
            if k not in x or k not in y: diffs.append((p + '/' + str(k), 'есть только в одном')); continue
            walk(x[k], y[k], p + '/' + str(k))
    elif isinstance(x, list):
        if len(x) != len(y): diffs.append((p, f'длина {len(x)} / {len(y)}')); return
        for i, (u, v) in enumerate(zip(x, y)): walk(u, v, f'{p}[{i}]')
    elif isinstance(x, float) and isinstance(y, (int, float)):
        if not (math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9) or (math.isnan(x) and math.isnan(y))): diffs.append((p, f'{x} / {y}'))
    elif x != y: diffs.append((p, f'{str(x)[:60]} / {str(y)[:60]}'))
walk(a, b, '')
print('расхождений:', len(diffs)); [print(' ', *d) for d in diffs]
