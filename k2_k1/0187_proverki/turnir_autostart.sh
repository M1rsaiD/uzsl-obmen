#!/bin/bash
# Автозапуск турнира после загрузки («да» автора 01.12): проверка 5 п. (OBMEN 436) → turnir-e1 с JS=0.
# Сломано что-то — не запускает, пишет «!!!»: решает автор. Условия 1–5 к1 0163 / к3 0060 (OBMEN 438–439).
cd ~/uzsign/osnovnaya_model || exit 1
exec >> runs/turnir_autostart.log 2>&1
echo "$(date '+%F %T') загрузка; жду 2 мин"; sleep 120
for m in TURNIR_E1_g2.done TURNIR_E1.done TURNIR_FREEZE; do [ -e runs/$m ] && { echo "есть $m — не нужно"; exit 0; }; done
systemctl --user is-active -q turnir-e1 && { echo "turnir-e1 уже идёт"; exit 0; }
CR=$(journalctl -b -1 -n 1 -o short-unix --no-pager 2>/dev/null | awk 'NR==1 && $1 ~ /^[0-9.]+$/ {print int($1)}')  # пусто/ошибка → стоп (условие 4)
[ -n "$CR" ] || { echo "!!! нет времени сбоя — не запускаю"; exit 1; }
OUT=$(CUDA_VISIBLE_DEVICES= nice -n 19 python -I ~/uzsign/_k2/tools/crash_check.py runs/TURNIR/train "$CR" 2>&1 | sed -E 's#/[^ ]*##g')
echo "$OUT"
J=runs/TURNIR/train_journal.csv
[ "$(tail -1 $J | awk -F, '{print NF}')" = "$(sed -n 2p $J | awk -F, '{print NF}')" ] && [ -z "$(tail -c1 $J)" ] || { echo "!!! последняя строка журнала битая — не запускаю"; exit 1; }
echo "$OUT" | command grep -q 'сломано [1-9]' && { echo "!!! есть сломанные файлы — не запускаю"; exit 1; }
echo "$OUT" | command grep -q 'ПРОВЕРКА ЗАКОНЧЕНА' || { echo "!!! проверка не дошла до конца — не запускаю"; exit 1; }
systemd-run --user --unit=turnir-e1 --collect -p WorkingDirectory=$PWD -p MemoryMax=40G -p MemorySwapMax=0 -E PATH="$PATH" -E HOME="$HOME" -E TURNIR_JOBS=1 -E TURNIR_JOBS_SMALL=0 bash -c "bash scripts/turnir_e1_chain.sh >> runs/turnir_e1_chain.log 2>&1"
sleep 5; echo "$(date '+%F %T') turnir-e1: $(systemctl --user is-active turnir-e1)"
