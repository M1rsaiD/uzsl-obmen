#!/usr/bin/env bash
# Самопроверка crash_check.py по условиям 1–5 (к1 0163, к3 0060). Всё во временном каталоге.
set -eu
PY=/home/error_404/.local/share/mise/installs/python/3.14.7/bin/python; CC=~/uzsign/_k2/tools/crash_check.py
B=$(mktemp -d ~/uzsign/_k2/cc_test.XXXX); trap 'rm -rf "$B"' EXIT; cd "$B"
mk_done() { mkdir -p "$1"; CUDA_VISIBLE_DEVICES= $PY -c "import torch; torch.save({'w':1}, '$1/w.pt')"; echo '{"n_test": 2}' > "$1/summary.json"; cp "$1/summary.json" "$1/metrics.json"; printf 'id,p\n1,a\n2,b\n' > "$1/predictions.csv"; $PY -c "import numpy as np; np.savez('$1/probs.npz', p=np.zeros(2))"; }
run() { CUDA_VISIBLE_DEVICES= $PY -I $CC t "$(date -d '1 minute ago' +%s)" 2>&1 | tail -20; }
verdict() { o=$(run); if echo "$o" | grep -qE "сломано [1-9]" || ! echo "$o" | grep -q "json: проверено [1-9]" || ! echo "$o" | grep -q "ПРОВЕРКА ЗАКОНЧЕНА"; then echo СТОП; else echo ЗАПУСК; fi; }
mk_done t/U/S/nat/f1/seed0
echo "1 всё цело: $(verdict) (ждём ЗАПУСК)"
mkdir -p t/U/S/nat/f2/seed0; head -c 500 /dev/urandom > t/U/S/nat/f2/seed0/ep3.pt
echo "2 одно оборванное задание: $(verdict) (ждём ЗАПУСК)"
mkdir -p t/U/S/nat/_oborvan_x/seed0; head -c 500 /dev/urandom > t/U/S/nat/_oborvan_x/seed0/ep1.pt
echo "3 + сломанный .pt в _oborvan_: $(verdict) (ждём ЗАПУСК, усл. 2)"
mkdir -p t/U/S/nat/f3/seed1; head -c 500 /dev/urandom > t/U/S/nat/f3/seed1/ep2.pt
echo "4 второе оборванное (> jobs=1): $(verdict) (ждём СТОП, усл. 3)"; rm -r t/U/S/nat/f3
head -c 500 /dev/urandom > t/U/S/nat/f1/seed0/w.pt
echo "5 сломанный .pt в завершённом: $(verdict) (ждём СТОП, усл. 3)"; CUDA_VISIBLE_DEVICES= $PY -c "import torch; torch.save({'w':1}, 't/U/S/nat/f1/seed0/w.pt')"
echo '{"n_test": 2' > src.json; touch -d '3 days ago' src.json; cp -p src.json t/U/S/nat/f1/seed0/metrics.json
echo "6 битый JSON со старым mtime (cp -p): $(verdict) (ждём СТОП, усл. 1)"
cp t/U/S/nat/f1/seed0/summary.json t/U/S/nat/f1/seed0/metrics.json
echo "7 после очистки: $(verdict) (ждём ЗАПУСК)"
mkdir -p t/U/S/nat/f4/seed0; echo '{"n_test": 2}' > t/U/S/nat/f4/seed0/summary.json
echo "8 summary без metrics (п. 5): $(verdict) (ждём СТОП, к3 3.3)"; rm -r t/U/S/nat/f4
mv t t_away; mkdir t
echo "9 пустой корень: $(verdict) (ждём СТОП, к3 3.2)"
