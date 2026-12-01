#!/usr/bin/env bash
# к3 0062 (копия 0061 под 0100): независимый прогон crash_check.py к2 (k2_k3/0100_proverki) — 6 случаев к2 + 3 своих,
# и две строки turnir_autostart.sh (9 — разбор времени сбоя, 14 — проверка журнала) на крайних входах.
# Вердикт строже, чем в selftest к2: СТОП и при отсутствии «ПРОВЕРКА ЗАКОНЧЕНА».
# Безвредно: всё во временном каталоге. Запуск: PY=<python с torch и numpy> bash proverka_k3.sh [каталог]
set -eu
PY=${PY:-python3}; CC=$(cd "$(dirname "$0")/../../k2_k3/0100_proverki" && pwd)/crash_check.py
B=$(mktemp -d "${1:-/tmp}/k3_cc.XXXX"); trap 'rm -rf "$B"' EXIT; cd "$B"
echo "crash_check.py blob: $(git -C "$(dirname "$CC")" hash-object "$CC")"
mk_done() { mkdir -p "$1"; $PY -c "import torch; torch.save({'w':1}, '$1/w.pt')"; echo '{"n_test": 2}' > "$1/summary.json"; cp "$1/summary.json" "$1/metrics.json"; printf 'id,p\n1,a\n2,b\n' > "$1/predictions.csv"; $PY -c "import numpy as np; np.savez('$1/probs.npz', p=np.zeros(2))"; }
run() { $PY -I "$CC" t "$(date -d '1 minute ago' +%s)" 2>&1; }
verdict() { o=$(run); if echo "$o" | grep -qE 'сломано [1-9]' || ! echo "$o" | grep -q 'ПРОВЕРКА ЗАКОНЧЕНА'; then echo СТОП; else echo ЗАПУСК; fi; }
mk_done t/U/S/nat/f1/seed0
echo "1 всё цело: $(verdict) (к2: ЗАПУСК)"
mkdir -p t/U/S/nat/f2/seed0; head -c 500 /dev/urandom > t/U/S/nat/f2/seed0/ep3.pt
echo "2 одно оборванное: $(verdict) (к2: ЗАПУСК)"
mkdir -p t/U/S/nat/_oborvan_x/seed0; head -c 500 /dev/urandom > t/U/S/nat/_oborvan_x/seed0/ep1.pt
echo "3 + сломанный .pt в _oborvan_: $(verdict) (к2: ЗАПУСК)"
mkdir -p t/U/S/nat/f3/seed1; head -c 500 /dev/urandom > t/U/S/nat/f3/seed1/ep2.pt
echo "4 второе оборванное: $(verdict) (к2: СТОП)"; rm -r t/U/S/nat/f3
head -c 500 /dev/urandom > t/U/S/nat/f1/seed0/w.pt
echo "5 сломанный .pt в завершённом: $(verdict) (к2: СТОП)"; $PY -c "import torch; torch.save({'w':1}, 't/U/S/nat/f1/seed0/w.pt')"
echo '{"n_test": 2' > src.json; touch -d '3 days ago' src.json; cp -p src.json t/U/S/nat/f1/seed0/metrics.json
echo "6 битый JSON, cp -p: $(verdict) (к2: СТОП)"; cp t/U/S/nat/f1/seed0/summary.json t/U/S/nat/f1/seed0/metrics.json
# свои случаи
head -c 500 /dev/urandom > src.pt; touch -d '3 days ago' src.pt; mk_done t/U/S/nat/f4/seed0; cp -p src.pt t/U/S/nat/f4/seed0/w.pt
echo "7 сломанный .pt в завершённом, cp -p (старый mtime): $(verdict) (жду СТОП — усл. 1 для .pt)"; rm -r t/U/S/nat/f4
mk_done t/U/S/nat/f5/seed0; rm t/U/S/nat/f5/seed0/metrics.json
echo "8 summary.json без metrics.json (п. 5 436): $(verdict); строка: $(run | grep 'summary без metrics')"; rm -r t/U/S/nat/f5
echo "-- строка 15 autostart (разбор времени сбоя):"
for s in '-- No entries --' '1796080392.123456 host kernel: x' ''; do
  printf '  вход «%s» → «%s»\n' "$s" "$(printf '%s\n' "$s" | awk 'NR==1 && $1 ~ /^[0-9.]+$/ {print int($1)}')"; done
echo "-- строка 20 autostart (журнал) на крайних входах:"
j14() { J=$1; [ -s $J ] && [ "$(tail -1 $J | awk -F, '{print NF}')" = "$(sed -n 2p $J | awk -F, '{print NF}')" ] && [ -z "$(tail -c1 $J)" ] && echo ПРОПУСК || echo СТОП; }
printf 'a,b,c\n1,2,3\n4,5,6\n' > ok.csv; printf 'a,b,c\n1,2,3\n4,5' > cut.csv; : > empty.csv
echo "  целый: $(j14 ok.csv) (жду ПРОПУСК); оборванный: $(j14 cut.csv) (жду СТОП)"
echo "  пустой: $(j14 empty.csv) (жду СТОП); нет файла: $(j14 none.csv 2>/dev/null) (жду СТОП)"
echo "-- crash_check.py на несуществующем корне (опечатка пути):"
out=$($PY -I "$CC" net_takogo "$(date +%s)" 2>&1); echo "$out" | sed 's/^/  /'
echo "  вердикт по правилам autostart (строки 21–23): $(echo "$out" | grep -qE 'сломано [1-9]' && echo СТОП || { echo "$out" | grep -q "json: проверено [1-9]" && echo "$out" | grep -q "ПРОВЕРКА ЗАКОНЧЕНА" && echo ЗАПУСК || echo СТОП; }) (жду СТОП)"
