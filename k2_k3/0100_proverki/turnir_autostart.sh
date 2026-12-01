#!/bin/bash
# Автозапуск турнира после СБОЯ питания («да» автора 01.12): проверка 5 п. (OBMEN 436) → turnir-e1 с JS=0.
# Сломано что-то — не запускает, пишет «!!!»: решает автор. Условия 1–5 (OBMEN 438–440), правки к1 0164 / к3 0061 (442–443).
PY=/home/error_404/.local/share/mise/installs/python/3.14.7/bin/python   # тот же, что в turnir_e1_chain.sh:13
export PATH='/home/error_404/.local/share/mise/command-wrappers/bin:/usr/share/omarchy/bin:/home/error_404/.local/share/../bin:/usr/local/sbin:/usr/local/bin:/usr/bin:/home/error_404/.local/bin:/usr/bin/site_perl:/usr/bin/vendor_perl:/usr/bin/core_perl:/home/error_404/.local/share/mise/installs/python/3.14.7/bin:/home/error_404/.local/share/mise/installs/claude/latest:/home/error_404/.local/share/mise/installs/codex/latest/bin:/home/error_404/.local/share/mise/installs/gh/latest/gh_2.103.3_linux_amd64/bin:/home/error_404/.local/share/mise/installs/node/latest/bin:/home/error_404/.local/share/mise/shims'   # = PATH ручного turnir-e1 01.12 11:42
JOBS=1   # = TURNIR_JOBS ниже и --jobs проверки
cd ~/uzsign/osnovnaya_model || exit 1
exec >> runs/turnir_autostart.log 2>&1
echo "$(date '+%F %T') загрузка; жду 2 мин"; sleep 120
for m in TURNIR_E1.done TURNIR_FREEZE; do [ -e runs/$m ] && { echo "есть $m — не нужно"; exit 0; }; done
systemctl --user is-active -q turnir-e1 && { echo "turnir-e1 уже идёт"; exit 0; }
[ -x "$PY" ] && "$PY" -c 'import torch, numpy' || { echo "!!! нет $PY с torch/numpy — не запускаю"; exit 1; }
# штатное выключение/перезагрузка (logind) — не сбой: решает автор (к1 0164 п. 3; признак сверен по загрузкам 11.11–01.12)
journalctl -b -1 -o cat --no-pager 2>/dev/null | command grep -qE 'System is (powering down|rebooting)' && { echo "штатное выключение — не запускаю"; exit 0; }
CR=$(journalctl -b -1 -n 1 -o short-unix --no-pager 2>/dev/null | awk 'NR==1 && $1 ~ /^[0-9.]+$/ {print int($1)}')  # пусто/ошибка → стоп (условие 4)
[ -n "$CR" ] || { echo "!!! нет времени сбоя — не запускаю"; exit 1; }
OUT=$(CUDA_VISIBLE_DEVICES= nice -n 19 "$PY" -I ~/uzsign/_k2/tools/crash_check.py runs/TURNIR/train "$CR" --jobs $JOBS 2>&1 | sed -E 's#/[^ ]*##g')
echo "$OUT"
J=runs/TURNIR/train_journal.csv
[ -s $J ] && [ "$(tail -1 $J | awk -F, '{print NF}')" = "$(sed -n 2p $J | awk -F, '{print NF}')" ] && [ -z "$(tail -c1 $J)" ] || { echo "!!! журнал пуст или последняя строка битая — не запускаю"; exit 1; }
echo "$OUT" | command grep -q 'сломано [1-9]' && { echo "!!! есть сломанные файлы — не запускаю"; exit 1; }
echo "$OUT" | command grep -q 'json: проверено [1-9]' || { echo "!!! JSON не найдены — не запускаю"; exit 1; }
echo "$OUT" | command grep -q 'ПРОВЕРКА ЗАКОНЧЕНА' || { echo "!!! проверка не дошла до конца — не запускаю"; exit 1; }
systemd-run --user --unit=turnir-e1 --collect -p WorkingDirectory=$PWD -p MemoryMax=40G -p MemorySwapMax=0 -E PATH="$PATH" -E HOME="$HOME" -E TURNIR_JOBS=$JOBS -E TURNIR_JOBS_SMALL=0 bash -c "bash scripts/turnir_e1_chain.sh >> runs/turnir_e1_chain.log 2>&1"
sleep 5; echo "$(date '+%F %T') turnir-e1: $(systemctl --user is-active turnir-e1)"
