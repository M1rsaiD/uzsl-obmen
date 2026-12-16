#!/usr/bin/env python3
"""к3 0085: имитация раскладки results/ выпуска v1.0 (к2 0121) из выгрузки 0001 — для проверки analysis/analyze.py.

python3 -I imitaciya_vypuska_k3.py <0001_article1_exports> <out_results_dir>
Как в выпуске: rec — 8-hex код на (space, record_id); records.csv.gz одной таблицей со space и n02_label_match;
manifest + space; фолд other и asl_signs (M11B) убраны; docs/label_review* → other_experiments/label_review/.
"""
import hashlib, shutil, sys
from pathlib import Path
import pandas as pd

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
RUNS = OUT / 'other_experiments'; RUNS.mkdir(parents=True, exist_ok=True)
code = lambda sp, rid: hashlib.sha1(f'{sp}:{rid}'.encode()).hexdigest()[:8]

imo = pd.read_csv(SRC / 'docs' / 'imo_norm_method.csv').set_index('record_id').norm_method
recs, maps = [], {}
for sp in ('slovo', 'bukva', 'uzsl', 'pilot'):
    r = pd.read_csv(SRC / 'records' / f'{sp}.csv.gz')
    maps[sp] = dict(zip(r.rec, (code(sp, x) for x in r.record_id)))
    out = pd.DataFrame({'space': sp, 'rec': [code(sp, x) for x in r.record_id], 'dataset': r.dataset, 'signer': r.signer,
                        'n02_label_match': r.record_id.map(imo) if sp == 'uzsl' else None})
    recs.append(out)
rec_all = pd.concat(recs)
assert not rec_all.duplicated(['space', 'rec']).any()
rec_all.to_csv(OUT / 'records.csv.gz', index=False)
shutil.copytree(SRC / 'classes', OUT / 'classes', dirs_exist_ok=True)

def space_of_row(row):  # та же логика, что в analyze.load_run для 0001
    ds = row.dataset
    if not ds:
        s = (row.condition + ' ' + row.path).lower()
        ds = 'bukva' if 'bukva' in s else 'pilot' if 'pilot' in s else 'uzsl' if 'uzsl' in s else 'asl_signs' if 'asl' in s else 'slovo'
    return {'slovo': 'slovo', 'bukva': 'bukva', 'pilot': 'pilot', 'uzsl': 'uzsl', 'IMO': 'uzsl', 'N01': 'uzsl', 'asl_signs': 'asl_signs'}[ds]

m = pd.read_csv(SRC / 'manifest.csv', dtype=str).fillna('')
m['space'] = [space_of_row(r) for r in m.itertuples()]
m = m[(m.space != 'asl_signs') & (m.series != 'M11B') & (m.fold != 'other')]
n = 0
for r in m[m.path != ''].itertuples():
    src = SRC / r.path; dst = RUNS / r.path; dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.name == 'predictions.csv.gz':
            d = pd.read_csv(f); d['rec'] = d.rec.map(maps[r.space]); assert d.rec.notna().all(), r.path
            d.to_csv(dst / f.name, index=False); n += 1
        elif f.is_file():
            shutil.copy2(f, dst / f.name)
for lab in {Path(p).parts[0] for p in m.path if p}:  # labels.json уровня условия/серии
    for f in (SRC / lab).rglob('labels.json'):
        t = RUNS / f.relative_to(SRC); t.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, t)
m.to_csv(RUNS / 'manifest.csv', index=False)
for d in ('cost', 'qc', 'budgets'):
    shutil.copytree(SRC / d, RUNS / d, dirs_exist_ok=True)
(RUNS / 'label_review').mkdir(exist_ok=True)
for f in (SRC / 'docs').glob('label_review_pairs*.csv'):
    shutil.copy2(f, RUNS / 'label_review' / f.name)
print('прогонов с предсказаниями', n, '; записей', len(rec_all))
