"""Независимая проверка пп. (а)–(в) письма к3 0080 (порт Sohn). Только чтение. Печать — только агрегаты:
без названий фолдов/источников (фолды корпуса — коды S01–S12 или «11-й фолд»), без точек и записей.

Запуск: CUDA_VISIBLE_DEVICES= nice -n 19 <python 3.14.7> verify_port.py [a] [b] [c]  > verify_port.out
"""
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

H = Path.home()
OM = H / "uzsign/osnovnaya_model"
V2 = H / "uzsign/uzsign_ai_v2"
sys.path[:0] = [str(OM / "src"), str(OM / "scripts")]
import torch  # noqa: E402

from mpk import sohn  # noqa: E402

PL = sohn.POINT_LANDMARKS
NB = OM / "third_party/sohn_islr/ISLR_1st_place_Hoyeol_Sohn.ipynb"
CODES = json.loads((V2 / "data/signer_codes.local.json").read_text())["signers"]


def code(fold: str) -> str:
    return CODES.get(fold, "11-й фолд")


def q(a, p):
    return float(np.percentile(np.asarray(a, float), p))


# ------------------------------------------------------------------------------------------------ (а)
def tf_preprocess(x543: np.ndarray, ref: int, max_len: int = 384) -> np.ndarray:
    """Своя numpy-запись ячейки 7 ноутбука (Preprocess.call) на [T, 543, 3], батч 1, float32."""
    x = x543[None].astype(np.float32)
    r = x[:, :, [ref]]
    n = (~np.isnan(r)).sum((1, 2), keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (np.where(np.isnan(r), 0, r).sum((1, 2), keepdims=True) / n).astype(np.float32)
    mean = np.where(np.isnan(mean), np.float32(0.5), mean)
    x = x[:, :, PL]
    d = x - mean
    dd = d * d
    with np.errstate(invalid="ignore", divide="ignore"):
        std = np.sqrt(np.where(np.isnan(dd), 0, dd).sum((1, 2), keepdims=True) / (~np.isnan(dd)).sum((1, 2), keepdims=True))
        x = (x - mean) / std
    x = x[:, :max_len][..., :2]
    T = x.shape[1]
    dx, dx2 = np.zeros_like(x), np.zeros_like(x)
    if T > 1:
        dx[:, :-1] = x[:, 1:] - x[:, :-1]
    if T > 2:
        dx2[:, :-2] = x[:, 2:] - x[:, :-2]
    out = np.concatenate([x.reshape(1, T, -1), dx.reshape(1, T, -1), dx2.reshape(1, T, -1)], -1)
    return np.nan_to_num(out, nan=0.0)[0]


def fake543(rng, T, face_absent_all=False):
    x = rng.uniform(0.2, 0.8, (T, 543, 3)).astype(np.float32)
    x[rng.random(T) < 0.4, 468:489] = np.nan          # левая кисть
    x[rng.random(T) < 0.3, 522:543] = np.nan          # правая кисть
    x[rng.random(T) < 0.1, :468] = np.nan             # лицо
    if face_absent_all:
        x[:, :468] = np.nan
        x[:, 468:489] = rng.uniform(0.2, 0.8, (T, 21, 3))   # хоть одна часть есть в каждом кадре
    keep = ~np.isnan(x[:, PL]).all((1, 2))            # filter_nans_tf по 118 точкам (ячейка 8, стр. 11–14)
    return x[keep]


def part_a():
    print("=== (а) нормировка")
    # 1. индексы
    print("A1 позиция 17 в POINT_LANDMARKS (с 0):", PL.index(17), "| sohn.LOCAL[REF_POINT]:", sohn.LOCAL[sohn.REF_POINT],
          "| REF_POINT:", sohn.REF_POINT, "| POINT_LANDMARKS[17] =", PL[17])
    assert PL.index(17) == 15 == sohn.LOCAL[sohn.REF_POINT] and PL[17] == 405
    # 2. ноутбук: порядок операций в ячейке 7
    nb = json.loads(NB.read_text())
    c7 = "".join(nb["cells"][7]["source"]).splitlines()
    find = lambda s: next(i for i, l in enumerate(c7, 1) if s in l)
    ln = {k: find(s) for k, s in (("ROWS", "ROWS_PER_FRAME = 543"), ("mean17", "tf.gather(x, [17], axis=2)"),
                                     ("nan05", "tf.constant(0.5,x.dtype)"), ("gather118", "tf.gather(x, self.point_landmarks, axis=2)"),
                                     ("std", "tf_nan_std(x, center=mean, axis=[1,2]"), ("norm", "x = (x - mean)/std"),
                                     ("crop", "x = x[:,:self.max_len]"), ("xy", "x = x[...,:2]"), ("nan0", "tf.constant(0.,x.dtype),x)"))}
    print("A2 ноутбук @", subprocess.run(["git", "-C", str(NB.parent), "rev-parse", "--short", "HEAD"], capture_output=True,
                                         text=True).stdout.strip(), "ячейка 7, строки:", ln)
    assert ln["mean17"] < ln["gather118"] < ln["std"] < ln["norm"] < ln["crop"] < ln["xy"] < ln["nan0"]
    std_def = [l for l in c7 if "return tf.math.sqrt(tf_nan_mean(d * d" in l]
    print("A2 tf_nan_std:", std_def[0].strip())
    c8 = "".join(nb["cells"][8]["source"]).splitlines()
    pp = [i for i, l in enumerate(c8, 1) if "filter_nans_tf(coord)" in l or "augment_fn(coord" in l or "Preprocess(max_len" in l]
    print("A2 ячейка 8 (preprocess): filter_nans → augment → Preprocess, строки", pp)
    # 3. порт = своя запись TF на синтетике (543 точки), контроль «17 = индекс в списке 118»
    rng = np.random.default_rng(20261216)
    dmax, dctl, dcrop = 0.0, 0.0, []
    for T in (2, 5, 37, 200, 384, 385, 500, 611):
        for face_all in (False, True):
            x = fake543(rng, T, face_all)
            p = sohn.preprocess(x[:, PL, :2])
            t = tf_preprocess(x, 17)
            assert p.shape == t.shape == (min(len(x), 384), 708)
            dmax = max(dmax, float(np.abs(p - t).max()))
            if not face_all:
                dctl = max(dctl, float(np.abs(p - tf_preprocess(x, 405)).max()))
            if len(x) > 384:
                dcrop.append(float(np.abs(p - sohn.preprocess(x[:384, PL, :2])).max()))
            if face_all:
                m, s = sohn.center_scale(x[:, PL, :2])
                assert np.array_equal(m, np.float32([0.5, 0.5])), m
    print(f"A3 порт против своей записи TF: max|Δ| = {dmax:.2e}; контроль ref = 405: max|Δ| = {dctl:.3f}; "
          f"T > 384: preprocess(x) против preprocess(x[:384]) max|Δ| = {min(dcrop):.3f}–{max(dcrop):.3f}")
    assert dmax < 1e-4 and dctl > 0.05 and min(dcrop) > 0
    # 4. что именно центр и масштаб (синтетика)
    x = fake543(rng, 120)[:, PL, :2]
    m, s = sohn.center_scale(x)
    c17 = np.nanmean(x[:, 15], 0)
    rms = np.sqrt(np.nanmean(((x - c17) ** 2).reshape(-1, 2), 0))
    own = np.nanstd(x.reshape(-1, 2), 0)
    print(f"A4 центр − nanmean(точка 17) = {np.abs(m - c17).max():.1e}; масштаб − RMS(118 точек − центр) = "
          f"{np.abs(s - rms).max():.1e}; масштаб − собственное СКО осей = {np.abs(s - own).max():.3f}")
    assert np.abs(m - c17).max() < 1e-6 and np.abs(s - rms).max() < 1e-5
    # 5. эталон TF из reports/m13_port_check.json
    pc = json.loads((OM / "reports/m13_port_check.json").read_text())
    print("A5 m13_port_check.json: tf_version", pc["tf_version"], "preprocess_max_abs_diff", pc["preprocess_max_abs_diff"],
          "filter_equal", pc["filter_equal"])
    # 6. реальные кэши (агрегаты)
    for ds in ("slovo", "bukva", "uzsl"):
        with np.load(OM / f"cache/M13/{ds}.npz", allow_pickle=False) as z:
            xy, off = z["xy"], z["offsets"]
        keep = ~np.isnan(xy).all((1, 2))
        rec = np.repeat(np.arange(len(off) - 1), np.diff(off))
        xy, rec = xy[keep], rec[keep]
        n_rec = len(off) - 1
        T = np.bincount(rec, minlength=n_rec)
        p17 = xy[:, 15]
        has17 = ~np.isnan(p17).any(1)
        assert (np.isnan(p17).any(1) == np.isnan(p17).all(1)).all()
        cnt17 = np.bincount(rec, has17, n_rec)
        c = np.full((n_rec, 2), 0.5)
        for a in (0, 1):
            s1 = np.bincount(rec, np.where(has17, p17[:, a], 0), n_rec)
            c[:, a] = np.where(cnt17 > 0, s1 / np.maximum(cnt17, 1), 0.5)
        ok = ~np.isnan(xy)
        x64 = np.where(ok, xy, 0).astype(np.float64)
        N = np.stack([np.bincount(rec, ok[:, :, a].sum(1), n_rec) for a in (0, 1)], 1)
        S1 = np.stack([np.bincount(rec, x64[:, :, a].sum(1), n_rec) for a in (0, 1)], 1)
        S2 = np.stack([np.bincount(rec, (x64[:, :, a] ** 2).sum(1), n_rec) for a in (0, 1)], 1)
        scale = np.sqrt((S2 - 2 * c * S1 + c * c * N) / N)
        own = np.sqrt(S2 / N - (S1 / N) ** 2)
        ratio = scale / own
        # сверка своего векторного счёта с sohn.center_scale на 300 записях
        offk = np.concatenate([[0], np.cumsum(T)])
        for i in np.random.default_rng(1).choice(n_rec, 300, replace=False):
            m, s = sohn.center_scale(xy[offk[i]:offk[i + 1]])
            assert np.allclose(m, c[i], atol=1e-5) and np.allclose(s, scale[i], rtol=1e-4), (ds, i)
        # где точка 17: y растёт вниз; доля кадров y17 > y0 (верх губы, 0) > y1 (кончик носа, 1) — по кадрам, где есть все три
        y0, y1, y17 = xy[:, PL.index(0), 1], xy[:, PL.index(1), 1], xy[:, 15, 1]
        v = ~(np.isnan(y0) | np.isnan(y1) | np.isnan(y17))
        order = float(((y17[v] > y0[v]) & (y0[v] > y1[v])).mean())
        print(f"A6 {ds}: записей {n_rec}, кадров после filter_nans {len(xy)}; кадров без точки 17 {100 * (1 - has17.mean()):.2f} %; "
              f"записей без точки 17 во всех кадрах (центр 0,5) {(cnt17 == 0).sum()}; записей T > 384 {(T > 384).sum()} "
              f"(макс. T {T.max()}); масштаб / собственное СКО: x медиана {np.median(ratio[:, 0]):.3f}, p90 {q(ratio[:, 0], 90):.3f}; "
              f"y медиана {np.median(ratio[:, 1]):.3f}, p90 {q(ratio[:, 1], 90):.3f}; мин {np.nanmin(ratio):.4f}; "
              f"доля кадров y17 > y0 > y1: {order:.4f}")
        del xy, x64, ok


# ------------------------------------------------------------------------------------------------ (б)
def part_b():
    print("=== (б) параметры")
    pc = json.loads((OM / "reports/m13_port_check.json").read_text())["models"]
    body = set()
    for n in (33, 250, 682, 1001, 1034):
        torch.manual_seed(0)
        net = sohn.SohnNet(n, 192)
        trn = sum(p.numel() for p in net.parameters() if p.requires_grad)
        allp = sum(p.numel() for p in net.parameters())
        kc = sohn.keras_param_count(net)
        head = sum(p.numel() for nm, p in net.named_parameters() if nm.startswith("classifier."))
        buf = sum(b.numel() for b in net.buffers())
        heads = [nm for nm, _ in net.named_parameters() if nm.startswith("classifier.")]
        body.add(trn - head)
        tf = pc.get(str(n))
        print(f"B1 C={n}: обучаемые {trn}, все параметры {allp}, Keras-счёт {kc}, голова {head} (= 385·C: {head == 385 * n}; {heads}), "
              f"буферы {buf}; TF: {('total ' + str(tf['tf_total']) + ', trainable ' + str(tf['tf_trainable'])) if tf else 'нет'}")
        assert trn == allp == kc["trainable"] and head == 385 * n
        assert not tf or (tf["tf_total"] == kc["total"] and tf["tf_trainable"] == trn)
    print("B2 без головы (одинаково при любом C):", body)
    assert len(body) == 1
    # прогоны турнира
    rows = []
    for tag in ("slovo", "bukva", "uzsl_pre", "uzsl_scratch", "sb"):
        for m in sorted((OM / "runs/UzSohn" / tag).glob("*/seed*/metrics.json")):
            if "_oborvan" in m.parts:
                continue
            j = json.loads(m.read_text())
            rows.append((tag, j["n_classes"], j.get("params_torch"), (j.get("params_keras_count") or {}).get("trainable"), (j.get("params_keras_count") or {}).get("total")))
    for tag in ("slovo", "bukva", "uzsl_pre", "uzsl_scratch", "sb"):
        r = [x for x in rows if x[0] == tag]
        print(f"B3 runs/UzSohn/{tag}: прогонов {len(r)}; (классы, params_torch, Keras trainable, Keras total): {sorted(set(x[1:] for x in r), key=str)}")
    cost = json.loads((OM / "reports/turnir_cost.json").read_text())
    k3 = json.loads((H / "uzsign/_k2/obmen/stat1/out/turnir.json").read_text())["summary"]
    srows = [(r["dataset"], r["recipe"], r["condition"], r["params_m"]) for r in k3 if r["model"] == "Sohn" and r["members"] == "1"]
    print("B4 turnir.json к3 (Sohn, одиночка):", srows)
    print("B4 turnir_cost.json:", {ds: cost[ds]["Sohn"].get("params_m") if isinstance(cost[ds]["Sohn"], dict) else None
                                    for ds in ("Slovo", "Bukva", "UzSL") if ds in cost and "Sohn" in cost[ds]})


# ------------------------------------------------------------------------------------------------ (в)
def git_cfg(rev: str) -> dict:
    src = subprocess.run(["git", "-C", str(OM), "show", f"{rev}:src/mpk/sohn.py"], capture_output=True, text=True, check=True).stdout
    blk = src[src.index("CFG = dict("):]
    blk = blk[:blk.index(")  #") + 1]
    return eval(blk[len("CFG = "):], {"dict": dict})


def part_c():
    print("=== (в) рецепт на фолде корпуса")
    cfg_head = sohn.CFG
    cfgs = {r: git_cfg(r) for r in ("6343f1c", "a516167")}
    print("C0 CFG одинаков в HEAD, 6343f1c, a516167:", all(json.dumps(c, sort_keys=True) == json.dumps(cfg_head, sort_keys=True)
                                                         for c in cfgs.values()), "| CFG:", cfg_head)
    for tag in ("uzsl_pre", "uzsl_scratch"):
        ms = [m for m in sorted((OM / "runs/UzSohn" / tag).glob("*/seed*/metrics.json")) if "_oborvan" not in m.parts]
        J = [(m, json.loads(m.read_text())) for m in ms]
        folds = sorted({j["fold"] for _, j in J})
        seeds = sorted({j["seed"] for _, j in J})
        f = lambda k: sorted({json.dumps(j.get(k), sort_keys=True) for _, j in J})
        print(f"C1 {tag}: прогонов {len(J)}, фолдов {len(folds)} ({sorted(code(x) for x in folds)}), затравки {seeds}")
        for k in ("mode", "select", "epochs", "n_val", "stop_epoch", "limit_train", "ema", "balanced", "variant", "input", "inner_val",
                  "git_osnovnaya_model", "device", "save_from_epoch", "flags"):
            print(f"   {k}: {f(k)}")
        print("   cfg == sohn.CFG:", sum(json.dumps(j["cfg"], sort_keys=True) == json.dumps(cfg_head, sort_keys=True) for _, j in J), "/", len(J))
        nt = [j["n_train"] for _, j in J]
        spe = [j["steps_per_epoch"] for _, j in J]
        print(f"   n_train {min(nt)}–{max(nt)}; steps_per_epoch {sorted(set(spe))}; steps {sorted(set(j['steps'] for _, j in J))}; "
              f"steps_run == steps: {all(j['steps_run'] == j['steps'] for _, j in J)}; awp_start {sorted(set(j['awp_start_step'] for _, j in J))}; "
              f"late_dropout_start {sorted(set(j['late_dropout_start_step'] for _, j in J))}")
        assert all(j["steps_per_epoch"] == j["n_train"] // 512 and j["steps"] == 300 * j["steps_per_epoch"] and
                   j["awp_start_step"] == j["late_dropout_start_step"] == 15 * j["steps_per_epoch"] for _, j in J)
        per_fold = {}
        for _, j in J:
            per_fold.setdefault(code(j["fold"]), set()).add((j["n_train"], j["n_test"], j["steps"]))
        print("   по фолдам (n_train, n_test, steps):", dict(sorted(per_fold.items())))
        mac = [j["n_train"] for _, j in J if j["fold"] in CODES]
        print(f"   n_train 10 фолдов macro: {min(mac)}–{max(mac)}")
        inits = [j.get("init") for _, j in J]
        if tag == "uzsl_pre":
            okseed = all(re.search(r"runs/UzSohn/sb/all/seed(\d+)/best\.pt$", i["init_from"]) and
                         int(re.search(r"seed(\d+)/best", i["init_from"]).group(1)) == j["seed"] for (_, j), i in zip(J, inits))
            print(f"   init: из sb/all/seed<та же затравка>/best.pt — {okseed}; loaded {sorted(set(i['loaded'] for i in inits))}")
        else:
            print("   init:", sorted({json.dumps(i) for i in inits}))
        # log.csv
        info = []
        for m, j in J:
            with open(m.parent / "log.csv") as fh:
                rr = list(csv.DictReader(fh))
            info.append((len(rr), int(rr[0]["epoch"]), int(rr[-1]["epoch"]), int(rr[-1]["step"]) == j["steps"],
                         float(rr[0]["lr"]), float(rr[-1]["lr"]), all(r["val_loss"] == "" for r in rr)))
        print(f"   log.csv: строк {sorted(set(i[0] for i in info))}, эпохи {sorted(set((i[1], i[2]) for i in info))}, "
              f"последний шаг = steps {all(i[3] for i in info)}, lr эп.1 {min(i[4] for i in info):.6g}–{max(i[4] for i in info):.6g}, "
              f"lr эп.300 {min(i[5] for i in info):.4g}–{max(i[5] for i in info):.4g}, val пусто {all(i[6] for i in info)}")
        # что оценивается: predictions.csv = predictions_last.csv
        same = 0
        for m, _ in J:
            a, b = m.parent / "predictions.csv", m.parent / "predictions_last.csv"
            same += a.is_file() and b.is_file() and a.read_bytes() == b.read_bytes()
        print(f"   predictions.csv == predictions_last.csv: {same}/{len(J)}; best.pt нет: "
              f"{sum(not (m.parent / 'best.pt').exists() for m, _ in J)}/{len(J)}")
    # предобучение S+B
    J = [(m, json.loads(m.read_text())) for m in sorted((OM / "runs/UzSohn/sb/all").glob("seed4[2-6]/metrics.json"))]
    print("C2 sb/all seed42–46:", [(j["seed"], j["n_train"], j["n_val"], j["n_classes"], j["steps"], j["steps_run"], j["select"],
                                     j["best_epoch"], j["git_osnovnaya_model"] if isinstance(j["git_osnovnaya_model"], str) else
                                     json.dumps(j["git_osnovnaya_model"])[:80], json.dumps(j["cfg"], sort_keys=True) == json.dumps(cfg_head, sort_keys=True)) for _, j in J])
    # Slovo / Bukva
    for tag in ("slovo", "bukva"):
        J = [json.loads(m.read_text()) for m in sorted((OM / "runs/UzSohn" / tag).glob("fold*/seed*/metrics.json")) if "_oborvan" not in m.parts]
        be = [j["best_epoch"] for j in J]
        print(f"C3 {tag}: прогонов {len(J)}, select {sorted({j['select'] for j in J})}, best_epoch {min(be)}–{max(be)}, "
              f"n_classes {sorted({j['n_classes'] for j in J})}, steps {sorted({j['steps'] for j in J})}, "
              f"n_val {min(j['n_val'] for j in J)}–{max(j['n_val'] for j in J)}")
    # Э0 asl
    J = [json.loads(m.read_text()) for m in sorted((OM / "runs/UzSohn/asl_e0").glob("*/seed*/metrics.json"))]
    print("C4 asl_e0:", [(j["fold"][:3] if j["fold"].startswith("pf") else "?", j["n_train"], j["steps_per_epoch"], j["steps"],
                          j["steps_run"], j["stop_epoch"]) for j in J])
    # ноутбук: шаги у авторов
    nb = json.loads(NB.read_text())
    out20 = "".join("".join(o.get("text", [])) for o in nb["cells"][20].get("outputs", []))
    tv = re.search(r"train:(\d+) valid:(\d+)", out20)
    eps = re.findall(r"Epoch (\d+)/300", out20)
    spl = sorted(set(re.findall(r"(\d+)/\1 - ", out20)))
    ntr, nva = int(tv.group(1)), int(tv.group(2))
    print(f"C5 ноутбук: train {ntr}, valid {nva}, шагов/эпоху в выводе {spl}, {ntr // 512} × 300 = {ntr // 512 * 300}; "
          f"все данные {(ntr + nva)} // 512 × 300 = {(ntr + nva) // 512 * 300}; × 400 = {(ntr + nva) // 512 * 400}; "
          f"последняя эпоха в выводе {max(map(int, eps))}")
    c19 = "".join(nb["cells"][19]["source"])
    print("C5 ячейка 19:", [l.strip() for l in c19.splitlines() if "epoch" in l or "fp16" in l or "batch_size" in l])
    c18 = "".join(nb["cells"][18]["source"]).splitlines()
    print("C5 ячейка 18:", [(i, l.strip()) for i, l in enumerate(c18, 1) if "steps_per_epoch = " in l or "sv_loss)" in l or
                            "if fold != 'all':" in l or "load_weights(f'{CFG.output_dir}/{CFG.comment}-fold{fold}-best.h5')" in l])
    # A1 на корпусе (бюджет)
    import yaml
    for cond, v2 in (("transfer", V2 / "runs/loso"), ("scratch", V2 / "runs/loso1b/B1")):
        steps = []
        for y in list((OM / f"runs/TURNIR/train/UzSL/A1/native/{cond}").glob("*/seed[34].yaml")) + list(v2.glob("*/seed[012].yaml")):
            c = yaml.safe_load(y.read_text())
            steps.append((c["train"]["steps"], c["train"]["batch_size"], (c.get("finetune") or {}).get("freeze_steps")))
        st = [s for s, _, _ in steps]
        print(f"C6 A1 корпус {cond}: файлов {len(steps)}, шаги {min(st)}–{max(st)}, batch {sorted({b for _, b, _ in steps})}, "
              f"примеров {min(st) * 128 / 1e6:.2f}–{max(st) * 128 / 1e6:.2f} млн, freeze_steps {sorted({str(f) for *_, f in steps})[:6]}")


if __name__ == "__main__":
    parts = sys.argv[1:] or ["a", "b", "c"]
    for p in parts:
        {"a": part_a, "b": part_b, "c": part_c}[p]()
        sys.stdout.flush()
