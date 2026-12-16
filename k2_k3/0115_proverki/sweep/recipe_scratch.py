"""Группа 3, корпус с нуля: Sohn (авторов) − Sohn (общий) по векторам 0114 — Δ, 95 % ДИ (BOOT UzSL), точный счёт «хуже».
Плюс: число пар Э3 на корпусе «нет (П1)» до и после правки В3 (e3.md в runs/TURNIR/_bak_dopusk_0512 и текущий)."""
import csv, gzip, json, re
from fractions import Fraction
from pathlib import Path
import numpy as np
H = Path.home() / 'uzsign'; EX = H / '_k2/obmen/k2_k3/0114_turnir_export'
BJ = json.load(open(EX / 'bootstrap.json', encoding='utf-8')); O = BJ['signer_order']['UzSL']
def ps(rec):
    n, d = {}, {}
    for r in csv.DictReader(gzip.open(EX / f'vectors/summary/UzSL/Sohn/single/1/{rec}/scratch.csv.gz', 'rt', encoding='utf-8')):
        if r['signer'] == 'other': continue
        n[r['signer']] = n.get(r['signer'], 0) + Fraction(r['value']).limit_denominator(10); d[r['signer']] = d.get(r['signer'], 0) + 1
    return n, d
a, den = ps('native'); b, _ = ps('shared')
x = np.array([float((a[s] - b[s]) / den[s]) for s in O])
idx = np.random.default_rng(BJ['BOOT']['UzSL']['seed']).integers(0, len(O), (BJ['BOOT']['UzSL']['B'], len(O)))
print(f"корпус с нуля, Sohn авторов − общий: {100 * x.mean():+.2f} {np.round(100 * np.quantile(x[idx].mean(1), [.025, .975]), 2)}; хуже {(x < 0).sum()}/10, лучше {(x > 0).sum()}")
for name in ('_bak_dopusk_0512/e3.md', 'e3.md'):
    t = (H / 'osnovnaya_model/runs/TURNIR' / name).read_text(encoding='utf-8')
    sec = t.split('UzSL (transfer):')[1].split('###')[0]
    rows = [l for l in sec.splitlines() if l.startswith('| UzSL |') and '↳' not in l]
    print(name, 'однородных N = 5 на корпусе:', len(rows), '| «нет (П1)»:', sum('нет:' in l for l in rows))
