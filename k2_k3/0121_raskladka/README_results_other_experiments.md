# results/other_experiments/ — predictions of the experiments outside the tournament

Per-recording test predictions of every experiment of the article outside the tournament: Slovo and Bukva, the
official Slovo split, the corpus (LOSO), the external tests N01 and N02, the pilot and the robustness runs. These are
the files the analysis script (`analysis/analyze.py`) reads to compute the numbers of the tables. Record codes and class
indices are the same as in `../records.csv.gz` and `../classes/` (see `../README.md`).

Left out: the runs on asl-signs (series M11B), the corpus fold `other` (18 runs) and validation predictions.
Probabilities are not stored for these runs, except `p_pred` of the seven video models of M11.

## Files

- `manifest.csv` — one row per run (2 705 rows, 2 700 with files). Columns: `group`, `series`, `condition`, `dataset`
  (empty in some series), `protocol` (name of the split or protocol), `fold`, `seed`, `recipe`,
  `init`, `window_T`; `git_commit_model`, `git_commit_series`, `dirty` — commits of the private development
  repositories; `path` — folder of the run, relative to this folder; `n_test`, `top1`, `top5` — fractions;
  `note` — as in the source export, in Russian; `space` — record space and class dictionary of the run (added for this
  release; join `predictions.csv.gz` with `../records.csv.gz` on (`space`, `rec`)). Rows without `path` describe runs
  without test output.
- `<series>/<condition>/<fold>/seed<k>/predictions.csv.gz` — `rec`, `true`, `pred1`…`pred5` (class indices),
  `correct` (`pred1 == true`); M11 video models add `n_frames`, `p_pred`; EXT_N01 adds `in_head` (the true class is
  in the model's class list).
- `<series>/<condition>/<fold>/seed<k>/metrics.json` — metrics and the full configuration written by the training code.
- `labels.json` — the class list (head) of a model: one per condition, or one per run where the head depends on the
  fold (UZ_step1b A and B). Class names as in `../classes/<space>.json`.

Fold names: Slovo, Bukva — `fold1`…`fold5`, or `main` / `official` for runs on a single split (official Slovo split,
low-resource Bukva splits);
corpus — the test signer S01–S12; pilot — `test002` (= S11), `test003` (= S12); external tests — `all` (one model
trained on the whole corpus).

## Series and the tables of the article

Numbers are computed by `analysis/analyze.py` (section of its `numbers.json` in brackets); table numbers as in the
article.

| series | experiment | used for |
|---|---|---|
| M3, M7 (A1), M8, M11, M11G2, M11G3, M12 (M12-1), E1F, M1 (A0) | Slovo and Bukva, protocol P (5 folds) | Table 3 (`rsl`) |
| M9, M1, M7, M11 | official Slovo split, keypoint and video models | Table 4 (`official_slovo`) |
| UZ_step1, UZ_step1b, UZ_modelV, UZ_M12_slgcn | corpus, LOSO over 10 signers | Table 5 (`loso`) |
| EXT_N01, EXT_IMO (= N02) | external tests | Table 6 (`external`) |
| M9_7, M11P | pilot, LOSO over 2 participants | Table 7 (`pilot`) |
| M9_4 | robustness | Table 8 (`robustness`) |
| M6, M1 | few-shot Bukva | supplementary (`fewshot_bukva`) |
| M1; M12, M12_2, M11 | A0 baseline of the ablations; hybrid and released-code comparisons | `ablations_A0`; `m12_asl` (its asl-signs part used M11B, not released) |
| M4, M5 | M4: low-resource Bukva, Slovo input ablations; M5: Slovo model size and window | Table S1 (`ablations_A0`, with M1, M3, M7) |

The tournament (Tables 9, 10, S14) is in `../tournament/`.
