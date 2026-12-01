#!/usr/bin/env bash
# к1 0164: crash_check.py к2 (0187) — 6 случаев к2 + 6 моих. torch — заглушка (pickle), поэтому без -I.
# Вердикт как в turnir_autostart.sh: СТОП, если «сломано [1-9]» или нет «ПРОВЕРКА ЗАКОНЧЕНА».
set -eu
H=$(cd "$(dirname "$0")" && pwd); CC=${CC:-$H/../../k2_k1/0187_proverki/crash_check.py}
B=$(mktemp -d "${1:-/tmp}/k1_cc.XXXX"); trap 'rm -rf "$B"' EXIT; cd "$B"
py() { PYTHONPATH=$H/stub python3 "$@"; }
pt() { py -c "import torch; torch.save({'w':1}, '$1')"; }
bad() { head -c 500 /dev/urandom > "$1"; }
mk_done() { mkdir -p "$1"; pt "$1/w.pt"; echo '{"n_test": 2}' > "$1/summary.json"; cp "$1/summary.json" "$1/metrics.json"; printf 'id,p\n1,a\n2,b\n' > "$1/predictions.csv"; py -c "import numpy as np; np.savez('$1/probs.npz', p=np.zeros(2))"; }
CR=$(date -d '1 minute ago' +%s)
verdict() { o=$(py $CC t "$CR" 2>&1 || true); if echo "$o" | grep -qE 'сломано [1-9]' || ! echo "$o" | grep -q 'ПРОВЕРКА ЗАКОНЧЕНА'; then echo СТОП; else echo ЗАПУСК; fi; }
N=t/U/S/nat
mk_done $N/f1/seed0;                                   echo "1 всё цело: $(verdict) (ждём ЗАПУСК)"
mkdir -p $N/f2/seed0; bad $N/f2/seed0/ep3.pt;          echo "2 одно оборванное: $(verdict) (ждём ЗАПУСК)"
mkdir -p $N/_oborvan_x/seed0; bad $N/_oborvan_x/seed0/ep1.pt; echo "3 + сломанный .pt в _oborvan_: $(verdict) (ждём ЗАПУСК)"
mkdir -p $N/f3/seed1; bad $N/f3/seed1/ep2.pt;          echo "4 второе оборванное: $(verdict) (ждём СТОП)"; rm -r $N/f3
bad $N/f1/seed0/w.pt;                                  echo "5 сломанный .pt в завершённом: $(verdict) (ждём СТОП)"; pt $N/f1/seed0/w.pt
echo '{"n_test": 2' > src.json; touch -d '3 days ago' src.json; cp -p src.json $N/f1/seed0/metrics.json
echo "6 битый JSON, cp -p: $(verdict) (ждём СТОП)"; cp $N/f1/seed0/summary.json $N/f1/seed0/metrics.json
echo "-- мои случаи"
bad $N/f2/seed0/last.pt;                               echo "7 два сломанных .pt в одном оборванном: $(verdict) (ждём ЗАПУСК — задание одно)"
mk_done $N/f4/seed0; mkdir -p $N/f4/seed0/ckpt; bad $N/f4/seed0/ckpt/ep9.pt
echo "8 сломанный .pt во вложенной папке завершённого: $(verdict) (ждём СТОП)"; rm -r $N/f4
mk_done $N/f5/seed0; rm $N/f5/seed0/metrics.json; bad $N/f5/seed0/w.pt
echo "9 summary без metrics + сломанный .pt (+ оборванное f2): $(verdict) (СТОП — ложный, но безопасный)"; rm -r $N/f5
mkdir -p $N/f6/run0; bad $N/f6/run0/w.pt;              echo "10 сломанный .pt без seed*-родителя: $(verdict) (ждём СТОП)"; rm -r $N/f6
mk_done $N/f7/seed0; bad $N/f7/seed0/probs.npz;        echo "11 сломанный npz, summary после «сбоя»: $(verdict) (ждём СТОП, окно открыто)"; rm -r $N/f7
mk_done $N/f8/seed0; printf 'id,p\n1,a\n' > $N/f8/seed0/predictions.csv; echo "12 строк csv < n_test: $(verdict) (ждём СТОП)"; rm -r $N/f8
echo "13 итог после очистки: $(verdict) (ждём ЗАПУСК)"
