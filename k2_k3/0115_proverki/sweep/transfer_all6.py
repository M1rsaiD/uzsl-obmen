"""Перенос − с нуля на корпусе для всех шести моделей турнира (главный рецепт), 95 % ДИ как у стенда/turnir.py
(BOOT UzSL: B = 10 000, seed 20261104, порядок исполнителей bootstrap.json). Только чтение векторов 0114."""
import csv, gzip, json
from fractions import Fraction
from pathlib import Path
import numpy as np
EX = Path.home() / 'uzsign/_k2/obmen/k2_k3/0114_turnir_export'
BJ = json.load(open(EX / 'bootstrap.json', encoding='utf-8'))
O, B, SEED = BJ['signer_order']['UzSL'], BJ['BOOT']['UzSL']['B'], BJ['BOOT']['UzSL']['seed']
def ps(m, rec, cond):
    num, den, recs = {}, {}, []
    for r in csv.DictReader(gzip.open(EX / f'vectors/summary/UzSL/{m}/single/1/{rec}/{cond}.csv.gz', 'rt', encoding='utf-8')):
        recs.append(r['rec'])
        if r['signer'] == 'other': continue
        num[r['signer']] = num.get(r['signer'], 0) + Fraction(r['value']).limit_denominator(10); den[r['signer']] = den.get(r['signer'], 0) + 1
    return num, den, recs
for m in ('Sohn', 'A1', 'A2', 'MPK_large', 'SL-GCN', 'ST-GCN'):
    rec = 'shared' if m in ('SL-GCN', 'ST-GCN') else 'native'
    a, den, ra = ps(m, rec, 'transfer'); b, _, rb = ps(m, rec, 'scratch'); assert ra == rb
    d = np.array([float((a[s] - b[s]) / den[s]) for s in O])
    idx = np.random.default_rng(SEED).integers(0, len(O), (B, len(O)))
    lo, hi = 100 * np.quantile(d[idx].mean(1), [0.025, 0.975])
    ta = 100 * float(sum(a[s] / den[s] for s in O) / len(O)); tb = 100 * float(sum(b[s] / den[s] for s in O) / len(O))
    print(f'{m:9s} с нуля {tb:5.2f} → перенос {ta:5.2f}: {100 * d.mean():+.2f} [{lo:+.2f}; {hi:+.2f}] лучше {(d > 0).sum()}/{len(O)}')
