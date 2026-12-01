#!/usr/bin/env bash
# к3 0060: окно «за сутки до сбоя» нельзя закрывать сверху временем из журнала.
# journald пишет ERR..DEBUG на диск раз в SyncIntervalSec (по умолчанию 5 мин), поэтому
# последняя строка `journalctl -b -1` может быть раньше настоящего обрыва; файлы, записанные
# в этот промежуток, — самые рискованные. Безвредно: всё во временном каталоге, в конце удаляется.
# Запуск: bash okno_k3.sh [каталог на нужной ФС]
set -eu
base=$(mktemp -d "${1:-/tmp}/k3_okno.XXXX"); trap 'rm -rf "$base"' EXIT
cd "$base"; mkdir -p cell/job_done cell/job_live
echo '{"a":1}' > cell/job_done/metrics.json; touch -d '3 days ago' cell/job_done/metrics.json
since=$(date -d '1 day ago' '+%F %T')
t_j=$(date -d '2 minutes ago' '+%F %T')   # «последняя строка журнала» — на 2 мин раньше обрыва
head -c 1000 /dev/urandom > cell/job_live/model.pt   # запись после t_j, до обрыва (обрыв ≈ сейчас)
echo "ФС: $(df -T . | awk 'NR==2{print $2}')"
echo "-- окно [сутки до t_j ; t_j] (-newerct since ! -newerct t_j):"
find cell -path '*/_oborvan_*' -prune -o -type f -newerct "$since" ! -newerct "$t_j" -print | sort
echo "-- окно [сутки до t_j ; ∞) (-newerct since):"
find cell -path '*/_oborvan_*' -prune -o -type f -newerct "$since" -print | sort
