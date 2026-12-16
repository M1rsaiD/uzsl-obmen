"""к2 → письмо к3 0080, пункты (а)–(в): порт Sohn — точка 17 и нормировка, число параметров, рецепт на фолде корпуса.

Только чтение (osnovnaya_model, кэши M13, runs/UzSohn). Запуск:
  CUDA_VISIBLE_DEVICES= nice -n 19 ~/.local/share/mise/installs/python/3.14.7/bin/python port_check_k2.py | tee port_check_k2.out
Приватность: названия фолдов корпуса не печатаются (только число фолдов), точки не печатаются — только счётчики и доли.
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HOME = Path.home()
OM = HOME / "uzsign/osnovnaya_model"
RUNS = OM / "runs"
sys.path[:0] = [str(OM / "src"), str(HOME / "uzsign/uzsign_e1/src"), str(HOME / "uzsign/uzsign_ai_v2/src"), str(OM / "scripts")]
import torch  # noqa: E402

from mpk import sohn  # noqa: E402

P = sohn.POINT_LANDMARKS


def tf_like_preprocess(x543: np.ndarray, max_len: int = 384) -> np.ndarray:
    """Ячейка 7 ноутбука Sohn (Preprocess.call) на numpy: x [T, 543, C] → [min(T, max_len), 708]. Независимая запись
    (float64: сравнение с портом во float32 — до ошибки округления сумм)."""
    x543 = x543.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = x543[:, [17]]                                          # tf.gather(x, [17], axis=2) — индекс в 543
        mean = np.nansum(r, (0, 1)) / (~np.isnan(r)).sum((0, 1))   # tf_nan_mean(axis=[1, 2])
        mean = np.where(np.isnan(mean), 0.5, mean)
        x = x543[:, P]                                             # tf.gather(x, POINT_LANDMARKS, axis=2)
        d = x - mean
        std = np.sqrt(np.nansum(d * d, (0, 1)) / (~np.isnan(d)).sum((0, 1)))   # tf_nan_std(center=mean, axis=[1, 2])
        x = (x - mean) / std
    x = x[:max_len][..., :2]
    T = len(x)
    dx = np.zeros_like(x)
    dx2 = np.zeros_like(x)
    if T > 1:
        dx[:-1] = x[1:] - x[:-1]
    if T > 2:
        dx2[:-2] = x[2:] - x[:-2]
    out = np.concatenate([x.reshape(T, -1), dx.reshape(T, -1), dx2.reshape(T, -1)], 1)
    return np.nan_to_num(out, nan=0.0).astype(np.float32)


def part_a() -> None:
    print("=" * 30, "(а) точка 17 и нормировка", "=" * 30)
    print(f"sohn.REF_POINT = {sohn.REF_POINT}; LOCAL[17] = {sohn.LOCAL[17]}; POINT_LANDMARKS[15] = {P[15]}; "
          f"POINT_LANDMARKS[17] = {P[17]}; 17 в LIP: {17 in sohn.LIP}")
    assert sohn.REF_POINT == 17 and sohn.LOCAL[17] == 15 and P[15] == 17 and 17 in sohn.LIP and P[17] != 17
    import m13_build
    print(f"m13_build.GIS2E0[15] = {int(m13_build.GIS2E0[15])} (лицо Э0 = 75 + k: 75 + 17 = 92)")
    assert int(m13_build.GIS2E0[15]) == 92

    nb = json.loads((OM / "third_party/sohn_islr/ISLR_1st_place_Hoyeol_Sohn.ipynb").read_text())
    c7 = "".join(nb["cells"][7]["source"]).splitlines()
    c8 = "".join(nb["cells"][8]["source"])
    pat = {"rows": "ROWS_PER_FRAME = 543", "g17": "tf.gather(x, [17], axis=2)", "nan05": "tf.constant(0.5",
           "gP": "tf.gather(x, self.point_landmarks, axis=2)", "std": "std = tf_nan_std(x, center=mean, axis=[1,2]",
           "norm": "x = (x - mean)/std", "cut": "x = x[:,:self.max_len]", "xy": "x = x[...,:2]"}
    ln = {k: next(i for i, s in enumerate(c7, 1) if v in s) for k, v in pat.items()}
    for k in pat:
        print(f"  ноутбук ячейка 7, строка {ln[k]}: {c7[ln[k] - 1].strip()}")
    assert ln["g17"] < ln["gP"] < ln["std"] < ln["norm"] < ln["cut"] < ln["xy"]
    assert "(-1,ROWS_PER_FRAME,3)" in c8 and "coord = filter_nans_tf(coord)" in c8 and "augment_fn(coord" in c8
    print("  ячейка 8: decode → (-1, 543, 3); preprocess: filter_nans_tf → [augment_fn] → Preprocess — да")

    rng = np.random.default_rng(20261216)
    # 1) порт (118 точек, LOCAL[17]) = запись ячейки 7 на 543 точках; контроль — «17 как индекс списка 118»
    worst = 0.0
    for T in (5, 60, 383, 384, 385, 611):
        x = rng.uniform(0.1, 0.9, (T, 543, 3)).astype(np.float32)
        x[rng.random(T) < 0.5, 468:489] = np.nan
        x[: max(1, T // 10), 522:543] = np.nan
        x[rng.random(T) < 0.2, :468] = np.nan                    # нет лица → нет и точки 17 в этих кадрах
        keep = ~np.isnan(x[:, P]).all((1, 2))                     # filter_nans_tf
        x = x[keep]
        worst = max(worst, float(np.abs(sohn.preprocess(x[:, P, :2]) - tf_like_preprocess(x)).max()))
    print(f"(1) sohn.preprocess(118 точек, float32) против записи ячейки 7 на 543 точках (float64), T = 5…611: "
          f"max |Δ| = {worst:.3g} (округление float32)")
    assert worst < 1e-4
    x = rng.uniform(0.1, 0.9, (60, 543, 3)).astype(np.float32)
    wrong = x.copy()
    wrong[:, 17] = x[:, P[17]]                                    # если бы 17 было индексом в списке 118 (точка 321)
    dd = float(np.abs(sohn.preprocess(x[:, P, :2]) - tf_like_preprocess(wrong)).max())
    print(f"    контроль: «17 = индекс в списке 118» (точка 543-сетки {P[17]}) даёт другой выход: max |Δ| = {dd:.3g}")
    assert dd > 1e-3

    # 2) центр и масштаб: что именно считается
    x = rng.uniform(0.1, 0.9, (80, 118, 2)).astype(np.float32)
    x[rng.random((80, 118)) < 0.2] = np.nan
    x[:30, 15] = np.nan
    mean, std = sohn.center_scale(x)
    c = np.nanmean(x[30:, 15], 0)                                 # кадры 0–29 без точки 17; прочие NaN — тоже пропуск
    rms = np.sqrt(np.nanmean((x - c) ** 2, (0, 1)))
    sd_own = np.nanstd(x.reshape(-1, 2), 0)
    print(f"(2) центр = среднее точки 17 по кадрам, где она есть: |Δ| = {np.abs(mean - c).max():.2g}; "
          f"масштаб = √(среднее (x − центр)²) по всем 118 точкам и кадрам, отдельно x и y: |Δ| = {np.abs(std - rms).max():.2g}; "
          f"СКО вокруг собственного среднего отличается: отношение {np.round(std / sd_own, 3).tolist()}")
    assert np.abs(mean - c).max() < 1e-6 and np.abs(std - rms).max() < 1e-5
    x2 = x.copy()
    x2[:, 15] = np.nan
    m2, _ = sohn.center_scale(x2)
    print(f"    точки 17 нет ни в одном кадре → центр = {m2.tolist()} (0,5 по каждой оси)")
    assert np.allclose(m2, 0.5)
    # 3) клип длиннее 384: центр и масштаб — по всему клипу, окно — первые 384 кадра
    x = rng.uniform(0.1, 0.9, (500, 118, 2)).astype(np.float32)
    x[400:] += 0.3
    a, b = sohn.preprocess(x), sohn.preprocess(x[:384])
    print(f"(3) T = 500: выход {a.shape}; preprocess(x) против preprocess(x[:384]): max |Δ| = {np.abs(a - b).max():.3g} "
          f"(центр и масштаб берут и кадры 385–500)")
    assert a.shape == (384, 708) and np.abs(a - b).max() > 1e-3

    # 4) наши данные (кэши M13): точка 17 отсутствует во всей записи → центр 0,5; RMS от центра против собственного СКО
    print("(4) кэши cache/M13 (кадры после filter_nans, как Recs): только счётчики")
    for name in ("slovo", "bukva", "uzsl"):
        with np.load(OM / f"cache/M13/{name}.npz", allow_pickle=False) as z:
            xy, off = z["xy"], z["offsets"]
        keep = ~np.isnan(xy).all((1, 2))
        n = len(off) - 1
        no17 = fr17 = frames = 0
        ratio = []
        for i in range(n):
            r = xy[off[i]:off[i + 1]][keep[off[i]:off[i + 1]]]
            p17 = np.isfinite(r[:, 15, 0])
            frames += len(r)
            fr17 += int((~p17).sum())
            no17 += int(not p17.any())
            mean, std = sohn.center_scale(r)
            with np.errstate(invalid="ignore"):
                ratio.append(std / np.nanstd(r.reshape(-1, 2), 0))
        ratio = np.array(ratio)
        q = np.nanpercentile(ratio, [10, 50, 90], 0).round(3)
        print(f"  {name}: записей {n}, кадров {frames}; кадров без точки 17: {fr17} ({100 * fr17 / frames:.2f} %); "
              f"записей без точки 17 во всех кадрах (центр 0,5): {no17}; масштаб / собственное СКО, p10/p50/p90 "
              f"x: {q[:, 0].tolist()}, y: {q[:, 1].tolist()}")
        del xy


def part_b() -> dict:
    print("=" * 30, "(б) число параметров", "=" * 30)
    ref = json.loads((OM / "reports/m13_port_check.json").read_text())["models"]
    torch.manual_seed(0)
    out = {}
    for n in (33, 250, 682, 1001, 1034):
        net = sohn.SohnNet(n, 192)
        tr = sum(p.numel() for p in net.parameters())
        k = sohn.keras_param_count(net)
        head = sum(p.numel() for p in net.classifier.parameters())
        buf = sum(b.numel() for _, b in net.named_buffers())
        tf = ref.get(str(n))
        out[n] = tr
        print(f"  {n:>5} кл.: torch (все nn.Parameter, обучаемые) {tr:,}; как Keras summary {k['total']:,} "
              f"(обучаемые {k['trainable']:,} + необучаемые {k['non_trainable']:,}: бегущие средние BN + счётчик LateDropout); "
              f"буферы torch {buf:,}; голова (Dense 384 → {n}, со смещением) {head:,} = 385·{n}; без головы {tr - head:,}; "
              f"TF (m13_port_check.json, всего / обучаемые): {'—' if tf is None else f'{tf["tf_total"]:,} / {tf["tf_trainable"]:,}'}")
        assert head == 385 * n and k["trainable"] == tr
        if tf:
            assert tf["tf_total"] == k["total"] and tf["tf_trainable"] == tr
    return out


def run_dirs(globs: list[str]) -> list[Path]:
    out = []
    for g in globs:
        out += sorted(p for p in RUNS.glob(g) if p.is_dir() and not p.name.startswith("_") and not p.parent.name.startswith("_"))
    return out


CELLS = {  # как turnir_eval.cell: UzSohn/… → M13/… → TURNIR/train/…
    "Slovo (родной, с нуля)": ["UzSohn/slovo/fold*/seed*", "M13/slovo/fold*/seed*", "TURNIR/train/Slovo/Sohn/native/scratch/*/seed*"],
    "Bukva (родной, с нуля)": ["UzSohn/bukva/fold*/seed*", "M13/bukva/fold*/seed*", "TURNIR/train/Bukva/Sohn/native/scratch/*/seed*"],
    "предобучение S+B": ["UzSohn/sb/all/seed4[2-6]", "M13/sb/all/seed*"],
    "корпус: перенос": ["UzSohn/uzsl_pre/*/seed*", "M13/uzsl_pre/*/seed*", "TURNIR/train/UzSL/Sohn/native/transfer/*/seed*"],
    "корпус: с нуля": ["UzSohn/uzsl_scratch/*/seed*", "M13/uzsl_scratch/*/seed*", "TURNIR/train/UzSL/Sohn/native/scratch/*/seed*"],
    "справка: Э0 на asl-signs (данные соревнования, 5 фолдов)": ["UzSohn/asl_e0/pf*/seed*"],
}


def rng_(v: list) -> str:
    v = [x for x in v if x is not None]
    if not v:
        return "—"
    return f"{min(v):,}" if min(v) == max(v) else f"{min(v):,}–{max(v):,} (медиана {sorted(v)[len(v) // 2]:,})"


def part_bc(params: dict) -> None:
    print("=" * 30, "(б, в) прогоны турнира: metrics.json и log.csv", "=" * 30)
    cfg0 = json.loads(json.dumps(sohn.CFG))
    for cell, globs in CELLS.items():
        ds = [d for d in run_dirs(globs) if (d / "metrics.json").is_file()]
        ms = [json.loads((d / "metrics.json").read_text()) for d in ds]
        folds = {m["fold"] for m in ms}
        print(f"-- {cell}: прогонов {len(ms)}, фолдов {len(folds)}, затравки {sorted(Counter(m['seed'] for m in ms).items())}")
        if not ms:
            continue
        cnt = lambda key: dict(Counter(json.dumps(m.get(key), ensure_ascii=False, sort_keys=True) for m in ms))
        for key in ("set", "mode", "select", "epochs", "stop_epoch", "limit_train", "variant", "input", "ema", "balanced",
                    "inner_val", "n_classes"):
            print(f"   {key}: {cnt(key)}")
        print(f"   cfg = sohn.CFG: {Counter(m['cfg'] == cfg0 for m in ms)}; batch {cfg0['batch_size']}, lr {cfg0['lr']}, "
              f"lr_min {cfg0['lr_min']}, wd·lr {cfg0['weight_decay']}, warmup {cfg0['warmup']}, epoch {cfg0['epoch']}, "
              f"awp {cfg0['awp']} λ {cfg0['awp_lambda']} с эпохи {cfg0['awp_start_epoch']}, LateDropout с эпохи "
              f"{cfg0['dropout_start_epoch']}, label_smoothing {cfg0['label_smoothing']}, max_len {cfg0['max_len']}")
        for key in ("n_train", "n_val", "n_test", "steps_per_epoch", "steps", "steps_run", "awp_start_step",
                    "late_dropout_start_step", "best_epoch"):
            print(f"   {key}: {rng_([m.get(key) for m in ms])}")
        ok = all(m["steps"] == m["epochs"] * m["steps_per_epoch"] == m["steps_run"] and m["steps_per_epoch"] == m["n_train"] // 512
                 and m["awp_start_step"] == m["late_dropout_start_step"] == 15 * m["steps_per_epoch"] for m in ms)
        print(f"   steps = 300·⌊n_train/512⌋ = steps_run, AWP и LateDropout с шага 15·⌊n_train/512⌋: {ok}")
        pt = Counter(m.get("params_torch") for m in ms)
        pk = Counter((m.get("params_keras_count") or {}).get("total") for m in ms)
        print(f"   params_torch: {dict(pt)}; params_keras_count.total: {dict(pk)}; "
              f"= сборке на ЦП: {all(m['params_torch'] == params[m['n_classes']] for m in ms if m.get('params_torch') is not None)}")
        inits = [m.get("init") for m in ms]
        if any(inits):
            pat = Counter(re.sub(r"seed\d+", "seed<k>", str(Path(i["init_from"]).relative_to(OM) if Path(i["init_from"]).is_absolute()
                                                           else i["init_from"])) for i in inits if i)
            same = all(i and f"seed{m['seed']}/" in i["init_from"] for i, m in zip(inits, ms))
            print(f"   init: {dict(pat)}; затравка весов = затравке прогона: {same}; "
                  f"загружено тензоров: {dict(Counter(i['loaded'] for i in inits if i))}")
        else:
            print("   init: нет (с нуля)")
        g = [m.get("git_osnovnaya_model") or {} for m in ms]
        print(f"   код (git_osnovnaya_model): {dict(Counter((x.get('commit', '?')[:9], x.get('dirty')) for x in g))}")
        if any(m["set"] == "uzsl" for m in ms):   # 10 фолдов macro (без корзины «other»; названия фолдов не печатаются)
            mm = [m for m in ms if m["fold"] != "other"]
            print(f"   без «other» ({len({m['fold'] for m in mm})} фолдов, {len(mm)} прогонов): n_train {rng_([m['n_train'] for m in mm])}; "
                  f"n_test {rng_([m['n_test'] for m in mm])}; steps_per_epoch {rng_([m['steps_per_epoch'] for m in mm])}; "
                  f"steps {rng_([m['steps'] for m in mm])}; образцов за прогон (steps·512) {rng_([m['steps'] * 512 for m in mm])}")
        # log.csv: строк = эпох; lr последней эпохи
        rows, lr_last, lr_first = [], [], []
        for d in ds:
            lines = (d / "log.csv").read_text().splitlines()[1:]
            rows.append(len(lines))
            lr_first.append(float(lines[0].split(",")[5]))
            lr_last.append(float(lines[-1].split(",")[5]))
        print(f"   log.csv: строк (эпох) {dict(Counter(rows))}; lr в конце 1-й эпохи {min(lr_first):.4g}–{max(lr_first):.4g}; "
              f"lr в конце последней {min(lr_last):.3g}–{max(lr_last):.3g}")


def part_c_extra() -> None:
    print("=" * 30, "(в) справки: шаги у авторов; данные предобучения A1", "=" * 30)
    nb = json.loads((OM / "third_party/sohn_islr/ISLR_1st_place_Hoyeol_Sohn.ipynb").read_text())
    c18 = "".join(nb["cells"][18]["source"])
    assert "steps_per_epoch = num_train//CFG.batch_size" in c18 and "awp_step = CFG.awp_start_epoch * steps_per_epoch" in c18
    out20 = "".join("".join(o.get("text", [])) for o in nb["cells"][20].get("outputs", []))
    spe = sorted({int(a) for a, b in re.findall(r"\b(\d+)/(\d+) \[", out20) if a == b} |
                 {int(a) for a, b in re.findall(r"\b(\d+)/(\d+)\b", out20) if a == b and int(a) > 1})
    print(f"  ноутбук, ячейка 18: steps_per_epoch = num_train//CFG.batch_size; AWP и dropout — с 15·steps_per_epoch")
    print(f"  ноутбук, вывод ячейки 20 (их CV, фолд 0): шагов в эпохе {spe} → 300 эпох = {300 * spe[0]:,} шагов; "
          f"на всех данных соревнования 300·⌊94 477/512⌋ = {300 * (94477 // 512):,}")
    for f in sorted((RUNS / "TURNIR/train/pretrain/A1/all").glob("seed*/config.yaml")):
        print(f"  предобучение A1 турнира {f.parent.name}: {sorted(set(re.findall(r'split: (splits/[\w.]+)', f.read_text())))}")
    print(f"  предобучение Sohn (m13_train.records, set sb): splits/slovo_pretrain_all.json + splits/bukva_pretrain_all.json")
    # для сравнения бюджетов: A1 турнира на корпусе (затравки 3, 4 раннера турнира; 0–2 — прежние прогоны uzsign_ai_v2, не читаются)
    for cond in ("transfer", "scratch"):
        st = []
        for f in (RUNS / "TURNIR/train/UzSL/A1/native").glob(f"{cond}/*/seed*/config.yaml"):
            t = f.read_text()
            st.append((int(re.search(r"^\s*steps:\s*(\d+)", t, re.M).group(1)), int(re.search(r"^\s*batch_size:\s*(\d+)", t, re.M).group(1))))
        print(f"  A1 турнира, корпус, {cond}: прогонов {len(st)}; шагов {min(a for a, _ in st):,}–{max(a for a, _ in st):,}; "
              f"батч {sorted({b for _, b in st})}; примеров {min(a * b for a, b in st):,}–{max(a * b for a, b in st):,}")


if __name__ == "__main__":
    part_a()
    prm = part_b()
    part_bc(prm)
    part_c_extra()
