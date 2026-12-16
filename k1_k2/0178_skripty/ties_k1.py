"""к1: доля исполнителей с d_s < 0 — float64 (numpy.sum по строкам файла) против точного счёта (value*2520 — целые).
Перебор всех упорядоченных пар одиночных строк (single) в одном наборе и условии."""
import sys, glob, itertools, numpy as np, pandas as pd
root = sys.argv[1]
L = 2520
rows = {}
for f in sorted(glob.glob(f'{root}/vectors/summary/*/*/single/1/*/*.csv.gz')):
    ds, model, _, _, recipe, cond = f.split('/')[-6:]; cond = cond[:-7]
    d = pd.read_csv(f); d = d[d.signer != 'other']
    k = d.value.to_numpy() * L; ki = np.rint(k)
    assert np.abs(k - ki).max() < 1e-6, f
    g = d.assign(ki=ki.astype(np.int64)).groupby('signer', sort=True)
    fl = g.value.apply(lambda v: np.sum(v.to_numpy(dtype=np.float64)))
    ex = g.ki.sum(); den = g.size()
    rows[(ds, cond, model, recipe)] = (fl, ex, den)
diff, total, ties_any = [], 0, 0
for (ka, a), (kb, b) in itertools.permutations(rows.items(), 2):
    if ka[:2] != kb[:2]: continue
    assert a[2].equals(b[2])
    df = (a[0] - b[0]) / a[2]; de = a[1] - b[1]
    total += 1; ties_any += int((de == 0).any())
    nf, ne = int((df < 0).sum()), int((de < 0).sum())
    if nf != ne: diff.append((ka, kb, nf, ne, len(de)))
print('пар (упорядоченных):', total, '; с ничьими d_s = 0:', ties_any, '; доля «хуже» расходится:', len(diff))
for ka, kb, nf, ne, n in diff:
    print(f'{ka[0]}/{ka[1]}: {ka[2]}({ka[3]}) − {kb[2]}({kb[3]}): float {nf}/{n}, точно {ne}/{n}')
