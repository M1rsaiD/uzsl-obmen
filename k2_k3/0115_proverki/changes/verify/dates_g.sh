#!/usr/bin/env bash
# Регистрация до прогонов (п. (г)): даты коммитов предрег. и первых/последних строк журналов. Только чтение.
OM="$HOME/uzsign/osnovnaya_model"
for c in 0688911 a302d0f e03b7ad de33aad 64983fb; do git -C "$OM" log -1 --format="%h %ci %s" "$c" | cut -c1-110; done
echo "-- E2 список и правило не менялись de33aad → 64983fb (блоб 8603d29): изменённые места (только добавления в конце):"
git -C "$OM" diff -U0 de33aad 64983fb -- reports/TURNIR_prereg.md | command grep -E "^@@"
git -C "$OM" rev-parse 64983fb:reports/TURNIR_prereg.md
echo "-- журналы"
sed -n '55p' "$OM/runs/uzsohn_chain.log" | cut -c1-60
sed -n '102p' "$OM/runs/uzsohn_stage2_chain.log" | cut -c1-70
sed -n '14p;149p' "$OM/runs/turnir_e2_chain.log" | cut -c1-110
stat -c '%s байт %y %n' "$OM/runs/UzSohn_E2.done" | sed "s|$HOME|~|"
