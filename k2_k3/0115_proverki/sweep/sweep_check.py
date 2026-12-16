#!/usr/bin/env python3
"""к2, 0202 sweep: проверка прочих фактов к2 в статье 1 v2.5 (разд. 4.4, 5.2, 6.8, табл. 9–10, S10/S14).
Только чтение. Печатает исполнителей только S-кодами; имён фолдов корпуса не печатает.
Запуск: CUDA_VISIBLE_DEVICES= nice -n 19 <python 3.14.7> -I sweep_check.py > sweep_check.out
"""
import csv, gzip, json, re, subprocess
from fractions import Fraction
from pathlib import Path
import numpy as np

H = Path.home() / 'uzsign'
OM = H / 'osnovnaya_model'
EX = H / '_k2/obmen/k2_k3/0114_turnir_export'
TJ = json.load(open(H / '_k2/obmen/stat1/out/turnir.json', encoding='utf-8'))
TR = OM / 'runs/TURNIR'
COND = {'Slovo': 'scratch', 'Bukva': 'scratch', 'UzSL': 'transfer'}
MAINREC = lambda m: 'shared' if m in ('SL-GCN', 'ST-GCN') else 'native'


def vec(ds, model, kind='single', members=1, recipe=None, cond=None):
    p = EX / 'vectors/summary' / ds / model / kind / str(members) / (recipe or MAINREC(model)) / f'{cond or COND[ds]}.csv.gz'
    rows = list(csv.DictReader(gzip.open(p, 'rt', encoding='utf-8')))
    return [r['rec'] for r in rows], np.array([r['signer'] for r in rows]), np.array([float(r['value']) for r in rows])


def pair_counts(ds, a, b):
    """«хуже» по-стендовому (numpy.sum float64 в порядке файла) и точно (value·2520 — целые)."""
    ra, sa, va = vec(ds, **a); rb, sb, vb = vec(ds, **b)
    assert ra == rb and (sa == sb).all()
    sig = [s for s in dict.fromkeys(sa) if s != 'other']
    wf = we = bt = 0; dmac = []
    for s in sig:
        m = sa == s
        f = np.sum(va[m]) - np.sum(vb[m])
        ia = sum(int(round(x * 2520)) for x in va[m]); ib = sum(int(round(x * 2520)) for x in vb[m])
        assert all(abs(x * 2520 - round(x * 2520)) < 1e-6 for x in np.r_[va[m], vb[m]])
        wf += f < 0; we += ia < ib; bt += ia > ib
        dmac.append(Fraction(ia - ib, 2520 * int(m.sum())))
    return dict(n=len(sig), worse_float=int(wf), worse_exact=int(we), better_exact=int(bt), delta=100 * float(sum(dmac) / len(dmac)))


def out(*a): print(*a, flush=True)

# ---------------------------------------------------------------- A. Отбракованные прогоны (manifest 0114)
out('== A. Отбракованные по П1 прогоны (manifest.csv 0114) и когда обучены их ячейки')
M = list(csv.DictReader(open(EX / 'manifest.csv', encoding='utf-8')))
ex = [r for r in M if 'отбракован при выгрузке' in r['note']]
for r in ex:
    cell = [x for x in M if (x['dataset'], x['model'], x['recipe'], x['condition']) == (r['dataset'], r['model'], r['recipe'], r['condition']) and x['commit_train']]
    cm = sorted({x['commit_train'] for x in cell})
    dates = [subprocess.run(['git', '-C', str(OM), 'log', '-1', '--format=%ci', c], capture_output=True, text=True).stdout.strip() for c in cm]
    out(f"  {r['dataset']} {r['model']} {r['recipe']} {r['condition']} {r['fold']} seed{r['seed']} | коммиты ячейки {cm} от {dates}")
pre = subprocess.run(['git', '-C', str(OM), 'log', '-1', '--format=%ci %h', '4dcd4bb'], capture_output=True, text=True).stdout.strip()
out(f'  предрег. турнира (до новых прогонов): {pre}; всего отбраковано: {len(ex)}')
ret = [r for r in M if 'возвращён после заморозки' in r['note']]
out(f'  возвращено после заморозки (В3): {len(ret)} — ' + '; '.join(f"{r['model']} {r['recipe']} {r['condition']} {r['fold']} s{r['seed']} @{r['commit_train']}" for r in ret))

# ---------------------------------------------------------------- B. «Исп. хуже»: стенд против точного счёта
out('\n== B. «Исполнители хуже»: стенд (float64, порядок файла) против точного счёта — строки табл. 10 и S14')
S = lambda **k: k
rows = {}
for ds in ('Slovo', 'UzSL'):
    for o in ('A1', 'SL-GCN'):
        rows[f'MAIN {ds}: Sohn - {o}'] = (ds, S(model='Sohn'), S(model=o))
for ds in ('Slovo', 'UzSL', 'Bukva'):
    for o in ('SL-GCN', 'ST-GCN', 'A2', 'MPK_large'):
        rows[f'{ds}: A1 - {o}'] = (ds, S(model='A1'), S(model=o))
for o in ('A1', 'SL-GCN'):
    rows[f'Bukva: Sohn - {o}'] = ('Bukva', S(model='Sohn'), S(model=o))
for ds in ('Slovo', 'Bukva', 'UzSL'):
    rows[f'{ds}: Sohn native - Sohn shared'] = (ds, S(model='Sohn', recipe='native'), S(model='Sohn', recipe='shared'))
for m in ('Sohn', 'A1', 'SL-GCN'):
    rows[f'UzSL: {m} transfer - scratch'] = ('UzSL', S(model=m, cond='transfer'), S(model=m, cond='scratch'))
rows['UzSL: Sohnx5 - Sohn'] = ('UzSL', S(model='Sohn', kind='ens_homo', members=5), S(model='Sohn'))
rows['Slovo: Sohnx5 - Sohn'] = ('Slovo', S(model='Sohn', kind='ens_homo', members=5), S(model='Sohn'))
rows['Slovo: mixed5 - Sohnx5'] = ('Slovo', S(model='A2+MPK_large+ST-GCN+SL-GCN×2', kind='ens_mixed', members=5, recipe='native'), S(model='Sohn×5', kind='ens_mixed', members=5, recipe='native'))
rows['UzSL: mixed5 - Sohnx5'] = ('UzSL', S(model='MPK_large×2+ST-GCN+SL-GCN×2*', kind='ens_mixed', members=5, recipe='native'), S(model='Sohn×5', kind='ens_mixed', members=5, recipe='native'))
diff = 0; diff_pct = 0
for k, (ds, a, b) in rows.items():
    try:
        c = pair_counts(ds, a, b)
    except FileNotFoundError as e:
        out(f'  {k}: нет файла {e.filename.split("summary/")[-1]}'); continue
    tj = TJ['main'].get(k[5:]) if k.startswith('MAIN') else TJ['reference'].get(k)
    flag = ''
    if c['worse_float'] != c['worse_exact']:
        diff += 1
        pf, pe = round(100 * c['worse_float'] / c['n']), round(100 * c['worse_exact'] / c['n'])
        diff_pct += pf != pe
        flag = f"  <-- стенд {c['worse_float']} ({pf} %), точно {c['worse_exact']} ({pe} %)"
    out(f"  {k:36s} Δ={c['delta']:+.3f} хуже точно {c['worse_exact']}/{c['n']} лучше {c['better_exact']} | turnir.json: "
        f"{(round(tj['delta'], 3), tj['worse'], tj['better_signers']) if tj else '—'}{flag}")
out(f'  строк, где точный счёт меньше стендового: {diff}; из них печатный % меняется в {diff_pct}')

# ---------------------------------------------------------------- C. До и после правки допуска (В3)
out('\n== C. pairs.md / e3.md до правки (runs/TURNIR/_bak_dopusk_0512) и после')
num = r'([+-−]?\d+\.\d+)'


def parse(p):
    d = {}
    sec = ''
    for ln in open(p, encoding='utf-8'):
        if ln.startswith('#'): sec = ln.strip()
        m = re.match(r'\| (\w+) \| (.+?) \| ' + num + r' \| \[' + num + '; ' + num + r'\] \| ([^|]*) \| (?:' + num + r' \[' + num + '; ' + num + r'\])?', ln)
        if not m: continue
        key = re.sub(r' \[[^\]]*\]', '', m.group(2))  # без состава смешанных
        f = lambda x: float(x.replace('−', '-')) if x else None
        d[(sec[:40], m.group(1), key)] = dict(d=f(m.group(3)), lo=f(m.group(4)), hi=f(m.group(5)), v=m.group(6).strip(), md=f(m.group(7)), mlo=f(m.group(8)), mhi=f(m.group(9)), raw=m.group(2))
    return d


for name in ('pairs.md', 'e3.md'):
    A, B = parse(TR / '_bak_dopusk_0512' / name), parse(TR / name)
    common = set(A) & set(B)
    groups = {}
    for k in common:
        a, b = A[k], B[k]
        g = 'main' if (name == 'pairs.md' and k[0].startswith('# Э1 — главные')) else 'ref'
        g += ':↳' if '↳' in k[2] else ''
        mx = groups.setdefault(g, dict(d=0, ci=0, md=0, mci=0, verdict_changed=[], top=[]))
        dd = abs(a['d'] - b['d']); dci = max(abs(a['lo'] - b['lo']), abs(a['hi'] - b['hi']))
        mx['d'] = max(mx['d'], dd); mx['ci'] = max(mx['ci'], dci)
        if a['md'] is not None and b['md'] is not None:
            mx['md'] = max(mx['md'], abs(a['md'] - b['md'])); mx['mci'] = max(mx['mci'], abs(a['mlo'] - b['mlo']), abs(a['mhi'] - b['mhi']))
        if a['v'] != b['v']: mx['verdict_changed'].append((k[1], k[2], a['v'], b['v']))
        if dd > 0.06: mx['top'].append((k[1], k[2][:60], a['raw'][-60:], b['raw'][-60:], a['d'], b['d']))
    for g, mx in sorted(groups.items()):
        out(f"  {name} {g}: max|ΔΔ| {mx['d']:.2f}, max сдвиг границ {mx['ci']:.2f}, micro: Δ {mx['md']:.2f}, границы {mx['mci']:.2f}; "
            f"смена вывода: {mx['verdict_changed'] or 'нет'}")
        for t in mx['top']: out('     > 0,06:', t)
    out(f'  {name}: строк только до {len(set(A) - set(B))}, только после {len(set(B) - set(A))}')

# ---------------------------------------------------------------- D. Э0: −2,71
out('\n== D. Э0 (asl-signs): средняя по 5 фолдам кривая против кривой ноутбука')
ref = np.array(json.load(open(OM / 'reports/m13_sohn_ref_curve.json'))['val_categorical_accuracy']) * 100
cur = []
for k in range(1, 6):
    lg = {int(r['epoch']): float(r['val_top1']) * 100 for r in csv.DictReader(open(OM / f'runs/UzSohn/asl_e0/pf{k}/seed42/log.csv'))}
    cur.append([lg[e] for e in range(1, 84)])
cur = np.array(cur); o = cur.mean(0); ep = np.arange(20, 84)
ma = lambda x: np.array([x[max(0, i - 4):i + 1].mean() for i in range(len(x))])
raw = o[ep - 1] - ref[ep - 1]; dma = ma(o)[ep - 1] - ma(ref)[ep - 1]
out(f'  среднее сырых разностей эп. 20–83: {raw.mean():+.3f}; среднее разностей MA5: {dma.mean():+.3f}; max|MA5| {np.abs(dma).max():.2f}; max|сырых| {np.abs(raw).max():.2f}')
out(f'  эпоха 83: наша {o[82]:.2f}, ноутбук {ref[82]:.2f}, разность {o[82] - ref[82]:+.2f}; по фолдам эп. 83: {np.round(cur[:, 82], 2)}, размах {np.ptp(cur[:, 82]):.2f}')
out(f'  эпох в кривой ноутбука: {len(ref)}; эпох ниже кривой ноутбука (20–83): {(raw < 0).sum()} из {len(raw)}')
E = json.load(open(OM / 'reports/m13_e0_check.json')); out(f"  m13_e0_check.json: mean_diff_pp {E['mean_diff_pp']:.3f}, max_abs_diff_ma5_pp {E['max_abs_diff_ma5_pp']:.2f}, passed {E['passed']}")
sg = re.search(r'SOHN_GAP = ([\d.]+)', (OM / 'scripts/turnir_eval.py').read_text()).group(1); out(f'  turnir_eval.SOHN_GAP = {sg}')

# ---------------------------------------------------------------- E. Сверка порта с TF
out('\n== E. m13_port_check.json')
P = json.load(open(OM / 'reports/m13_port_check.json'))
for h, v in P['models'].items():
    out(f"  классов {h:>4}: TF {v['tf_total']} = PyTorch {v['torch_keras_count']['total']} ({v['params_equal']}); max|Δ логита| {v['max_abs_logit_diff_tf_vs_torch']:.2e}")
out(f"  TF {P['tf_version']}; головы в проверке: {sorted(int(h) for h in P['models'])} (1 034 — голова предобучения S+B — в проверке нет)")

# ---------------------------------------------------------------- F. Перенос − с нуля у всех шести моделей
out('\n== F. Корпус: перенос − с нуля, главный рецепт, все шесть моделей (точный счёт, Δ macro)')
for m in ('Sohn', 'A1', 'A2', 'MPK_large', 'SL-GCN', 'ST-GCN'):
    c = pair_counts('UzSL', S(model=m, cond='transfer'), S(model=m, cond='scratch'))
    out(f"  {m:9s} Δ {c['delta']:+.2f}; лучше {c['better_exact']}/{c['n']}, хуже {c['worse_exact']}")

# ---------------------------------------------------------------- G. Выборочно: сводка против текста 6.8 / табл. 9
out('\n== G. turnir_summary.csv (runs/TURNIR, 99 % ДИ, B 20 000): выборочные строки')
SM = list(csv.DictReader(open(TR / 'turnir_summary.csv', encoding='utf-8')))
get = lambda ds, m, kind='single', mem='1', rec=None, cond=None: next(r for r in SM if (r['dataset'], r['model'], r['kind'], r['members'], r['recipe'], r['condition']) == (ds, m, kind, mem, rec or MAINREC(m), cond or COND[ds]))
for args in (('UzSL', 'Sohn'), ('Slovo', 'Sohn'), ('UzSL', 'A1'), ('UzSL', 'SL-GCN'), ('Bukva', 'A2'), ('UzSL', 'Sohn', 'single', '1', None, 'scratch'),
             ('UzSL', 'A1', 'single', '1', None, 'scratch'), ('UzSL', 'SL-GCN', 'single', '1', None, 'scratch')):
    r = get(*args); out(f"  {args}: {r['top1']} [{r['top1_lo']}; {r['top1_hi']}] ci_level {r['ci_level']} n_seeds {r['n_seeds']}")
for ds in ('Slovo', 'Bukva', 'UzSL'):
    best = max((r for r in SM if r['dataset'] == ds and r['kind'] == 'single' and r['condition'] == COND[ds]), key=lambda r: float(r['top1']))
    out(f"  лучшая одиночка {ds}: {best['model']} {best['recipe']} {best['top1']}")
js = {(r['dataset'], r['model'], r['kind'], r['members'], r['recipe'], r['condition']): r for r in TJ['summary']}
same = sum(js[k]['top1'] == r['top1'] and js[k]['top1_lo'] == r['top1_lo'] for k, r in ((tuple(r[c] for c in ('dataset', 'model', 'kind', 'members', 'recipe', 'condition')), r) for r in SM))
out(f'  turnir.json summary = runs/TURNIR/turnir_summary.csv по top1 и lo: {same} из {len(SM)}')
out(f"  UzSL ST-GCN shared transfer ens_homo 5 в сводке: {any(k[:2] == ('UzSL', 'ST-GCN') and k[2:] == ('ens_homo', '5', 'shared', 'transfer') for k in js)}; "
    f"UzSL MPK_large native scratch ens_homo 4/5: {[m for m in ('4', '5') if ('UzSL', 'MPK_large', 'ens_homo', m, 'native', 'scratch') in js]}")
