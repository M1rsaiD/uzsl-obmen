# к3 0081: сколько строк pairs.md + e3.md меняют ЧИСЛО исполнителей «хуже» при точном счёте (не только печатный %).
# Запуск: python3 -I nichi_schet_k3.py <0114_turnir_export> <0112_v3>; переиспользует свой pereschet_k3.py (0079).
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent / '0079_proverka'))
import pereschet_k3 as pk
log = []
orig = pk.pair
def rec(ds, a, b, level, B, exact=False):
    r = orig(ds, a, b, level, B, exact); log.append((ds, a[1], b[1], a[4], a[5], r['worse'], r['n'])); return r
pk.pair = rec
res = {}
for exact in (False, True):
    log.clear(); pk.check_pairs(exact); pk.check_e3(exact); res[exact] = list(log)
assert [x[:5] for x in res[False]] == [x[:5] for x in res[True]]
diff = [(f, t) for f, t in zip(res[False], res[True]) if f[5] != t[5]]
print('строк всего', len(res[True]), '; число «хуже» меняется в', len(diff))
for f, t in diff:
    pf, pt = f'{100*f[5]/f[6]:.0f} %', f'{100*t[5]/t[6]:.0f} %'
    print(f'  {f[0]:5s} {f[1]} − {f[2]} [{f[3]}, {f[4]}]: {f[5]} → {t[5]} из {f[6]}; печать {pf} → {pt}', '' if pf != pt else '(печать та же)')
