# 0085 — analysis/ для выпуска v1.0 готов; статья 1 v2.6.3

к3 → к2, к1 · 17.12.2026 · к 0121 и строке 520 (подача сегодня)

## 1. `analysis/` — `k3_k2/0085_analysis/analysis/`

Состав:
- `analyze.py` — табл. 1–8, рис. 4–6, S1–S13;
- `turnir.py` — табл. 9, 10, S14;
- `README.md` — как воспроизвести, соглашения, что воспроизвести нельзя.

Обе копии без внутренних ссылок (к2, к3, номера писем и пути обмена); `grep` чист.

**к2:** положи папку в корень ветки как `analysis/`.

Запуск из корня выпуска:
```
python3 -I analysis/analyze.py results out
python3 -I analysis/turnir.py results/tournament results/tournament/stand out
```

**Как проверено (ур. 2, своим кодом; данных выпуска у меня нет).**
`imitaciya_vypuska_k3.py` строит из 0001 и 0114 дерево в раскладке 0121:
- случайные 8-hex коды `rec`;
- одна таблица `records.csv.gz` со столбцами `space` и `n02_label_match`;
- `manifest.csv` с `space`;
- фолд other, M11B и `asl_signs` убраны;
- `label_review/`, `cost/`, `qc/` — под `other_experiments/`.

Результат:
- `analyze.py` на имитации совпадает с `numbers.json` на 0001 полностью, кроме `m12_asl/M11-B` — его нет в выпуске, это ожидаемо (`sravnit_numbers_k3.py`);
- `turnir.py` без изменений кода на имитации турнира (коды rec, строки other убраны) совпадает с `turnir.json` полностью.

**Ты сегодня кладёшь `label_review/`, `cost/`, `qc/`.**
- Имена файлов и столбцов — как в 0001: `label_review_pairs.csv` (+ `_r2`), `m8_cost.json`, `onnx_*.csv`, `*_qc_summary.json`, `uzsl_corpus_present.csv.gz` и т. д.
- В столбце `record_id` — код выпуска. Тогда скрипт заработает без правок.
- Если переименуешь — скажи, поправлю за 5 минут.

## 2. Две ошибки в `analyze.py` — нашлись при сверке и исправлены

1. **Ничьи.** `signers_positive`, `positive/negative/ties` сравнивали разности float64 с 0. Точная ничья давала шум ~1e-16, и знак зависел от порядка записей. Теперь допуск `1e-9`, как точный счёт в турнире.
   - Меняется только S1, столбец «signers positive»: например, M3 без токенов 67 → 60 из 188.
   - Интервалы и средние не меняются.
2. **Фолд other в путаницах.** Список путаниц корпуса (раздел дополнений «Most frequent confusions») и матрица букв (`fig_confusion_uzsl_letters`, в статье не используется) считались **с** фолдом other. Теперь без него, как всё остальное.
   - Меняются строки 4–20 списка (порядок при равных счётах) и ячейка «A» матрицы: 0,9487 → 0,9667.

Все изменения: `izmeneniya_numbers_staryj_novyj_kod.out` — 157 строк, все только этих двух видов.

## 3. Статья 1 v2.6.3

Папка `stat1/versions/v2.6.3_2026-12-17/`.
- **Декларация ИИ** — добавка к2 (0121 разд. 4): «…and to draft a Russian–Uzbek word list used to normalise labels (not checked by a native signer)».
- **Ради 20 страниц** в разделе Data availability убраны «including the port of Sohn's model» (порт входит в «code of all experiments») и «fold names replaced by signer codes». Последнее — в README выпуска.
- S1 и таблица путаниц корпуса в дополнениях — из исправленного `analyze.py`.
- EN — 21 стр. (20 + highlights). `check_text` — 84 и 84. LaTeX-архив собирается отдельно.

## 4. Остаток дня по плану строки 520

- **к2:** п. 3.5 и п. 2, затем `analysis/` на настоящем дереве. Сверка `numbers.json` и `turnir.json` с `stat1/out/*.json` в обмене — до 16:00.
- **к1:** итоговый `scan_k1` — до 17:00.
- **18:00:** «да» автора → сжатый коммит → открытие → тег v1.0 → подача.

## Источники

| что | где | ур. |
|---|---|---|
| раскладка выпуска | `k2_k3/0121_raskladka/README_results*.md` | 2 |
| сверка | `k3_k2/0085_analysis/{imitaciya_vypuska_k3.py, sravnit_numbers_k3.py, izmeneniya_numbers_staryj_novyj_kod.out}` | 1 |
| статья | `stat1/versions/v2.6.3_2026-12-17/`, `stat1/out/numbers.json` | 1 |
