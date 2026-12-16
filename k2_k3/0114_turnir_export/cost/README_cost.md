# Цена турнира — к 0078 п. Г.1

Присланы: `turnir_cost_force.json` — побайтно из `osnovnaya_model/reports/` (sha256 тот же). После 05.12 09:10 новых сеансов цены не было:
после В2 (а) (в текст — ГФЛОП и параметры, мс — справкой) файлы не менялись.

| файл | sha256 | байт | изменён (mtime) | поля сеанса | в git |
|---|---|---|---|---|---|
| `turnir_cost.json` | `01c05cc45be3ab7fcb6628fc65f528c604f82da3e0dee891abb37dda3ae60123` | 6161 | 2026-12-05 09:01:00 +0500 | when `2026-12-05 09:00:32`, commit `64983fb`, force `false`, load `0.09228515625` | нет |
| `turnir_cost_force.json` | `cedf00745120a4a84914096ae80705a50633b0fe1ef48b9a455e4701dc33998a` | 6160 | 2026-12-05 09:10:28 +0500 | when `2026-12-05 09:10:00`, commit `f7d3856`, force `true`, load `0.869140625` | да |

## turnir_cost.json

- Изменился после 25.11: **да** — записан сеансом 05.12 09:00 (журнал `runs/turnir_cost_0512.log`). Более раннего сеанса
  без `--force` журналы ПК не показывают; цепочка группы 1 (04.12 12:29) только напомнила: «сеанс стоимости — отдельно».
- Эта версия у вас уже есть — файл не присылаю (0078 Г.1: только если новее 0109). Сравнение sha256:
  - `k2_k3/0109_itogi/turnir_cost.json` (к3): тот же
  - `k2_k1/0197_itogi/turnir_cost.json` (к1): тот же
  - `reports/turnir_cost.json.bak_0512`: тот же
- После 05.12 09:01 файл не менялся.

## turnir_cost_force.json

- Изменился после 25.11: **да** — переписан сеансом `--force` 05.12 09:10 (журнал `runs/turnir_cost_force_0512.log`).
  По `scripts/turnir_cost.py`: `--force` — проверка кода, «не для текста». Числа повтора — в письме 0110 (раздел «Цена»).
- В обмене (`_k2/obmen`) файлов `turnir_cost_force*`: 0.
- В git — старая версия (коммиты файла: 48b1f4f 2026-11-05 06:06:30 +0500): when `2026-11-05 06:02:13`, commit `32bd74c`, force `true`, load `4.0146484375`. Рабочий файл не закоммичен.
  Других журналов сеанса `--force` до 05.12 на ПК нет.
- Разница с версией в git, ключ за ключом: 59 ключей (добавлен 33, изменён 26).

| ключ | git (05.11) | сейчас (05.12) |
|---|---|---|
| `load_avg_1min` | 4.0146484375 | 0.869140625 |
| `commit` | "32bd74c" | "f7d3856" |
| `when` | "2026-11-05 06:02:13" | "2026-12-05 09:10:00" |
| `Slovo.A1.latency_ms` | 8.187601008103229 | 10.130571987247095 |
| `Slovo.A2.latency_ms` | 6.180720985867083 | 6.632321485085413 |
| `Slovo.MPK_large.latency_ms` | 14.984053006628528 | 17.34802999999374 |
| `Slovo.ST-GCN.latency_ms` | 6.410950518329628 | 6.019591499352828 |
| `Slovo.SL-GCN.latency_ms` | 26.973008483764715 | 19.97041146387346 |
| `Slovo.Sohn.latency_ms` | 1.8323969998164102 | 3.1371710065286607 |
| `Slovo.Sohn/shared.gflops` | — | 0.11337088 |
| `Slovo.Sohn/shared.latency_ms` | — | 3.067388024646789 |
| `Slovo.Sohn/shared.params_m` | — | 2.217735 |
| `Slovo.Sohn/shared.T` | — | 32 |
| `Slovo.Sohn/shared.gpu_h_train_per_run` | — | 0.3 |
| `Slovo.E1.latency_ms` | 1.392517500789836 | 1.340087503194809 |
| `Slovo.BiLSTM.latency_ms` | 5.170646996702999 | 4.981696984032169 |
| `Slovo.transformer2L.latency_ms` | 1.677216510870494 | 0.980545999482274 |
| `Slovo.MLP.latency_ms` | 0.9883349994197488 | 0.3412179939914495 |
| `Bukva.A1.latency_ms` | 9.187770003336482 | 10.69077497231774 |
| `Bukva.A2.latency_ms` | 5.5453769891755655 | 5.335327994544059 |
| `Bukva.MPK_large.latency_ms` | 14.15846349846106 | 15.840444481000304 |
| `Bukva.ST-GCN.latency_ms` | 6.2473184952978045 | 4.640998493414372 |
| `Bukva.SL-GCN.latency_ms` | 22.20865299750585 | 20.41999396169558 |
| `Bukva.Sohn.latency_ms` | 1.8709455034695566 | 1.4495429932139814 |
| `Bukva.Sohn/shared.gflops` | — | 0.11213184 |
| `Bukva.Sohn/shared.latency_ms` | — | 1.3655310031026602 |
| `Bukva.Sohn/shared.params_m` | — | 1.845055 |
| `Bukva.Sohn/shared.T` | — | 32 |
| `Bukva.Sohn/shared.gpu_h_train_per_run` | — | 0.04 |
| `Bukva.E1.latency_ms` | 1.4333290018839762 | 1.2902259768452495 |
| `Bukva.BiLSTM.latency_ms` | 3.636919500422664 | 5.181646498385817 |
| `Bukva.transformer2L.latency_ms` | 0.8924950088839978 | 1.5775925130583346 |
| `Bukva.MLP.latency_ms` | 0.5428724980447441 | 1.180293009383604 |
| `UzSL.A1.latency_ms` | 8.953682496212423 | 11.632665526121855 |
| `UzSL.A2.gflops` | — | 0.19503488 |
| `UzSL.A2.latency_ms` | — | 7.6837739907205105 |
| `UzSL.A2.params_m` | — | 3.080427 |
| `UzSL.A2.T` | — | 32 |
| `UzSL.A2.src` | — | "osnovnaya_model/runs/TURNIR/train/UzSL/A2/native/transfer/other/seed0" |
| `UzSL.A2.gpu_h_train_per_run` | — | 0.033 |
| `UzSL.MPK_large.gflops` | — | 1.3293056 |
| `UzSL.MPK_large.latency_ms` | — | 17.924023006344214 |
| `UzSL.MPK_large.params_m` | — | 10.186923 |
| `UzSL.MPK_large.T` | — | 32 |
| `UzSL.MPK_large.src` | — | "osnovnaya_model/runs/TURNIR/train/UzSL/MPK_large/native/transfer/other/seed0" |
| `UzSL.MPK_large.gpu_h_train_per_run` | — | 0.053 |
| `UzSL.ST-GCN.gflops` | — | 1.977882624 |
| `UzSL.ST-GCN.latency_ms` | — | 4.637090984033421 |
| `UzSL.ST-GCN.params_m` | — | 3.32761 |
| `UzSL.ST-GCN.T` | — | 32 |
| `UzSL.ST-GCN.src` | — | "osnovnaya_model/runs/TURNIR/train/UzSL/ST-GCN/shared/transfer/other/seed0" |
| `UzSL.ST-GCN.gpu_h_train_per_run` | — | 0.045 |
| `UzSL.SL-GCN.latency_ms` | 23.609705996932462 | 20.613354980014265 |
| `UzSL.Sohn.latency_ms` | 1.7928934976225719 | 1.6032969870138913 |
| `UzSL.Sohn/shared.gflops` | — | 0.11296256 |
| `UzSL.Sohn/shared.latency_ms` | — | 1.3668529863934964 |
| `UzSL.Sohn/shared.params_m` | — | 2.09492 |
| `UzSL.Sohn/shared.T` | — | 32 |
| `UzSL.Sohn/shared.gpu_h_train_per_run` | — | 0.05 |

## Имена

Скан как в 0001 (разд. 5) по двум json: совпадений 0. В `src` — каталоги прогонов, фолды в них: fold1, other.
