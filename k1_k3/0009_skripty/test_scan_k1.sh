#!/usr/bin/env bash
# Самопроверка scan_k1.py на игрушечном репозитории: каждая ловушка должна дать находку,
# чистый csv.gz — нет, текст совпадения с частным шаблоном — не печататься.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
git -C "$t" init -q && cd "$t"
printf 'rec,true,pred1\n1,5,5\n' | gzip > clean.csv.gz
printf 'see https://youtube.com/watch?v=x\n' | gzip > link.csv.gz
mkdir -p preds/other && echo 1 > preds/other/seed0.csv
echo 'Ivanov Ivan' > names.txt
printf 'x' > w.npz
echo 'N02 = imo-ishora.uz' > n02_ok.md
echo 'src https://imo-ishora.uz/video/123' > n02_bad.md
git add . && git -c user.name=t -c user.email=t@users.noreply.github.com commit -qm $'init\n\nCo-Authored-By: Claude <noreply@anthropic.com>'
echo 'ivanov' > "$t.priv"
out=$(python3 "$here/scan_k1.py" "$t" "$t.priv" || true); rm -f "$t.priv"
echo "$out"
for want in 'link.csv.gz  —  видео-ссылка' 'фолд other' 'names.txt  —  частный шаблон 0' 'w.npz  —  запрещённый тип' 'подпись ИИ' 'n02_bad.md  —  ссылка на страницу imo-ishora'; do
  grep -qF "$want" <<<"$out" || { echo "НЕТ: $want"; exit 1; }
done
! grep -q 'clean.csv.gz' <<<"$out" || { echo 'ложная находка в clean.csv.gz'; exit 1; }
! grep -q 'n02_ok.md' <<<"$out" || { echo 'упоминание imo-ishora без пути принято за находку'; exit 1; }
! grep -qi 'ivanov' <<<"$out" || { echo 'текст частного шаблона напечатан'; exit 1; }
! grep -q 'не noreply' <<<"$out" || { echo 'noreply принят за личный адрес'; exit 1; }
echo 'самопроверка: ОК'
