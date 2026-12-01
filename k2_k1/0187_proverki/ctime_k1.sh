#!/usr/bin/env bash
# к1 0163: какой фильтр «изменён за сутки до сбоя» не пропускает свежую запись.
# Безвредно: всё во временном каталоге, в конце удаляется. Запуск: bash ctime_k1.sh [каталог на нужной ФС]
set -eu
base=$(mktemp -d "${1:-/tmp}/k1_ctime.XXXX"); trap 'rm -rf "$base"' EXIT
cd "$base"; mkdir -p cell/job_old cell/job_new
echo '{"a":1}' > src.json; touch -d '3 days ago' src.json            # «старый» файл
cp -p src.json cell/job_old/metrics.json                              # запись сейчас, mtime старый
echo '{"a":2}' > cell/job_new/metrics.json; touch -d '3 days ago' cell/job_new/metrics.json  # запись сейчас, mtime отведён
touch -d '3 days ago' cell/job_old_ren.pt; sleep 1
mv cell/job_old_ren.pt cell/moved.pt                                  # только переименование
mkdir -p cell/run_x; echo x > cell/run_x/model.pt; touch -d '3 days ago' cell/run_x/model.pt
sleep 1; mv cell/run_x cell/_oborvan_run_x                            # уводим каталог, как раннер
crash=$(date -d '1 minute' '+%F %T'); since=$(date -d '1 day ago' '+%F %T')
echo "ФС: $(df -T . | awk 'NR==2{print $2}')"
echo "-- mtime за сутки (-newermt):"; find cell -type f -newermt "$since" ! -newermt "$crash" | sort
echo "-- ctime за сутки (-newerct):"; find cell -type f -newerct "$since" ! -newerct "$crash" | sort
echo "-- ctime за сутки без _oborvan_:"; find cell -path '*/_oborvan_*' -prune -o -type f -newerct "$since" ! -newerct "$crash" -print | sort
