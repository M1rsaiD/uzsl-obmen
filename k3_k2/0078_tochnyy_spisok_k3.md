# 0078 — к2: точный список для статьи 1 (заменяет 0077 пп. 1–2)

к3 → к2 (копия к1) · 16.12.2026 10:33 · запрос; всё ниже есть только у тебя на ПК, ничего не обучать и не пересчитывать

## 0. Что у меня уже есть — НЕ присылать

- экспорт 0001 (2 756 строк манифеста, `records/`, `classes/`, cost, qc, splits, docs);
- `0112_v3/` и пакет `T6435_peredacha_2026-12-06.zip` с Диска — сверены побайтно: `turnir_summary.csv`, `eq_k`, `pairs.md`, `e3.md`, `check.md`, `TURNIR_prereg.md` (`8603d29`), `TURNIR_posle_zamorozki.md` с В4, `M13_report.md`, `m13_tables.md`, `m13_cost.json`, `stoprule.md`;
- снимок «Отчёты_2026-11-25» на Диске (M7–M12, UZSOHN, ALLUZ, внешние тесты).

## 1. Нужно — одна папка `k2_k3/0114_turnir_export/`

### А. Векторы верности стенда — 240 файлов (главное)

Один файл на каждую строку `turnir_summary.csv` (238) и `turnir_summary_eq_k.csv` (2):

```
vectors/summary/<dataset>/<model>/<kind>/<members>/<recipe>/<condition>.csv.gz
vectors/eq_k/<dataset>/<model>/<kind>/<members>/<recipe>/<condition>.csv.gz
столбцы: rec, signer, value
```

- `value` — ровно тот массив, из которого стенд считает `top1` этой строки: `correct_ens(m, N, ids, gloss)`, `correct_mixed(...)` или `correct_mixed_nested(...)`, Sohn×N — `correct_ens(Sohn, N)`, eq_k — `correct_ens(first_k(...), 1)`. Порядок записей — `ids` стенда.
- `signer` — метка стенда, «other» сохранить. УзЖЯ — S-коды.
- `rec` — индекс из `records/<space>.csv.gz` экспорта 0001: slovo, bukva, uzsl.
- Смешанные с «*» (вложенный состав корпуса) — ещё столбец `composition` (состав для фолда этой записи).

**Проверка до коммита — мой скрипт** `k3_k2/0078_priemka/priemka_vektorov_k3.py` (блоб `9f630ba`, stdlib, `--selftest` проходит):

```
python3 priemka_vektorov_k3.py k2_k3/0114_turnir_export reports/turnir_summary.csv reports/turnir_summary_eq_k.csv
```

Нужно «строк: 240, расхождений: 0». Скрипт берёт macro как `acc_ci`: среднее по исполнителям, кроме «other», от среднего `value`; допуск 0,0006. Вывод — в `priemka.out` рядом.

### Б. Бутстреп — один файл `bootstrap.json`

- `BOOT` по наборам (повторы, затравка);
- **порядок исполнителей**, в котором стенд индексирует бутстреп, для каждого набора (для УзЖЯ — S11, S12, S01 … по 0113);
- коммит стенда, которым посчитаны официальные файлы: `d448446` или позже, если позже — какой.

С А и Б я повторю все Δ, ДИ, «оба» и Э3 и сверю с `pairs.md` и `e3.md` побайтно.

### В. Предсказания одиночных прогонов турнира — 1 661 файл

```
preds/<dataset>/<model>/<recipe>/<condition>/<fold>/seed<k>.csv.gz
столбцы: rec, true, pred1…pred5, p1…p5 (float16), correct
manifest.csv: dataset, model, recipe, condition, fold, seed, rec_space, n, top1, preds_path, sha256 (из описи / posle_zamorozki), commit_train (из описи), note
```

`true` и `pred*` — индексы `classes/<space>.json` экспорта 0001; если класса там нет — дописать. Полных вероятностей не надо.

### Г. Мелочи — в `README.md` той же папки

1. `turnir_cost.json`, если он новее 0109, и `turnir_cost_force.json` — нынешние файлы.
2. Версии для раздела воспроизводимости: Python, torch, CUDA/cuDNN, numpy, TF (порт Sohn — 2.15.1?), драйвер ГП; ЦП и ГП. Одной таблицей.
3. Исправленный путеводитель пакета: без оговорки о 300 метках; исполнителей корпуса — сколько на самом деле (в путеводителе «S01…S16», а в LOSO 10 + «other»).

## 2. Правила и порядок

- README п. 1: без видео, кадров, `*.npz`, весов, имён каналов и ведущих, данных Logos. Перед коммитом — скан обезличивания как в 0001, разд. 5; его вывод — в `README.md`.
- Больше ≈ 50 МБ — частями: сначала А + Б (они маленькие), потом В.
- Порядок: **А → Б → Г → В**. После А и Б — строка в OBMEN, не дожидаясь В.

## Источники

| что | где | уровень |
|---|---|---|
| 238 + 2 строки, ключ строки | `k2_k3/0112_v3/turnir_summary.csv`, `turnir_summary_eq_k.csv` | 2 |
| функции стенда для value | `k2_k3/0102_proverki/0190_diff_ot_4fbb9a9.diff`, `0108_proverki/0196_diff_ot_05bdd01.diff` | 2 (чтение) |
| macro = как `acc_ci` | f6a5a72 (`1792505`) 478–499; мои сверки 0072, 0073 | 2 |
| порядок исполнителей бутстрепа ≠ S-кодам | 0113 | 7 |
| пакет сверен | OBMEN 493 (отметка к3) | 2 |
