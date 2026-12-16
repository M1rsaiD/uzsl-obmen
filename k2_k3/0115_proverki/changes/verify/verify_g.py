"""Независимая проверка п. (г) письма к3 0080: изменения UzSohn (этапы 1–2, V_k ALL-UZ) и Э2 турнира (валидация П Slovo + Bukva).
Только чтение файлов на ПК; печать — только коды исполнителей S.., номера фолдов П (fold1..5) и числа. Имена фолдов корпуса не печатаются.
Запуск: CUDA_VISIBLE_DEVICES= nice -n 19 <python 3.14.7> -I verify_g.py > verify_g.out
"""
import csv
import json
from pathlib import Path

H = Path.home() / "uzsign"
OM = H / "osnovnaya_model"
RU = OM / "runs/UzSohn"
DEC = OM / "runs/UZSOHN"
SPL = H / "uzsign_ai_v2/splits"
CODES = json.loads((H / "uzsign_ai_v2/data/signer_codes.local.json").read_text())["signers"]
code = lambda f: CODES.get(f, "S??")


def rows(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def acc(r: list[dict]) -> float:
    return sum(int(x["correct"]) for x in r) / len(r)


print("== (1) Этапы 1–2 UzSohn: прогоны отбора на V_k ALL-UZ, затравка 48")
allz = json.loads((SPL / "uzsl_allz_loso.json").read_text())["folds"]
FOLDS = sorted(allz)
assert len(FOLDS) == 10
ARMS = {"v0": "uzsohn_sel_alluz_v0", "U02-1": "uzsohn_sel_alluz_in_u02s", "U02-2": "uzsohn_sel_alluz_in_u02c",
        "U01a": "uzsohn_sel_alluz_in_u01a", "U04": "uzsohn_sel_alluz_in_u04", "U01b": "uzsohn_sel_alluz_in_u01b"}
DFILE = {"U02-1": "in_u02s", "U02-2": "in_u02c", "U01a": "in_u01a", "U04": "in_u04", "U01b": "in_u01b"}
A, IDS = {}, {}
for arm, tag in ARMS.items():
    A[arm], IDS[arm] = {}, {}
    inputs, seeds, extra = set(), set(), set()
    for f in FOLDS:
        d = RU / tag / f / "seed48"
        m = json.loads((d / "metrics.json").read_text())
        r = rows(d / "predictions.csv")
        a = acc(r)
        assert abs(a - m["top1"]) < 1e-12, (arm, "top1 != predictions.csv")
        assert m["mode"] == "all" and m["inner_val"] and m["inner_val"] != f
        assert {x["signer_id"] for x in r} == {m["inner_val"]}, "записи счёта не только V_k"
        assert len(r) == m["n_test"]
        A[arm][f] = 100 * a
        IDS[arm][f] = {x["sample_id"] for x in r}
        inputs.add(tuple(m["input"]))
        seeds.add(m["seed"])
        on = sorted(k for k, v in m["flags"].items() if v) + (["variant"] if m.get("variant") else []) + \
            [k for k in ("ema", "balanced") if m.get(k)]
        extra.add(tuple(on))
    print(f"{arm:6s} input={sorted(inputs)} seed={sorted(seeds)} прочие рычаги={sorted(extra)}")
# одинаковые записи счёта у всех плеч в каждом фолде
for f in FOLDS:
    assert all(IDS[a][f] == IDS["v0"][f] for a in ARMS), f
vk_code = {f: code(json.loads((RU / ARMS['v0'] / f / 'seed48/metrics.json').read_text())["inner_val"]) for f in FOLDS}
n_score = sum(len(IDS["v0"][f]) for f in FOLDS)
print("V_k (по порядку внешних фолдов, коды):", [f"{code(f)}->{vk_code[f]}" for f in FOLDS])
print("записей в счёте отбора (V_k, все плечи одинаково):", n_score, "| по V_k:", sorted((vk_code[f], len(IDS['v0'][f])) for f in FOLDS))
mac = lambda arm: sum(A[arm].values()) / 10
print(f"контроль v0 macro V_k = {mac('v0'):.3f}")
for arm, fn in DFILE.items():
    dl = {f: A[arm][f] - A["v0"][f] for f in FOLDS}
    diff = sum(dl.values()) / 10
    better = sum(x > 0 for x in dl.values())
    j = json.loads((DEC / f"decide_uzsohn_sel_alluz_{fn}.json").read_text())
    same = (round(diff, 3) == j["diff"] and f"{better}/10" == j["better"] and j["current"] == "uzsohn_sel_alluz_v0"
            and round(mac(arm), 3) == j["macro_candidate"] and round(mac("v0"), 3) == j["macro_current"]
            and all(round(dl[f], 2) == j["per_vk"][f] for f in FOLDS))
    print(f"{arm:6s} macro {mac(arm):.3f}  Δ {diff:+.3f}  лучше {better}/10  принят(Δ≥{j['threshold']} и ≥6/10)="
          f"{diff >= j['threshold'] and better >= 6}  | decide.json: Δ {j['diff']:+.3f} {j['better']} accepted={j['accepted']} "
          f"против {j['current'] == 'uzsohn_sel_alluz_v0' and 'v0' or '??'} — совпало: {same}")

print("\n== (2) V_k этапов 1–2 и тест корпуса турнира")
loso = json.loads((SPL / "uzsl_loso.json").read_text())
tf = [f for f in loso["folds"] if len(loso["folds"][f]["test"]) >= loso["min_test"]]
small = [f for f in loso["folds"] if f not in tf]
T = set().union(*(set(loso["folds"][f]["test"]) for f in tf))
AT = set().union(*(set(allz[f]["test"]) for f in allz))
S = set().union(*IDS["v0"].values())
print(f"фолдов корпуса с тестом ≥ min_test {loso['min_test']}: {len(tf)}; вне macro: {len(small)} фолд(а) с тестом "
      f"{[len(loso['folds'][f]['test']) for f in small]}")
print("исполнители теста корпуса турнира:", sorted(code(f) for f in tf))
print("исполнители V_k этапов 1–2:     ", sorted(vk_code.values()))
print("наборы совпадают:", sorted(code(f) for f in tf) == sorted(vk_code.values()))
print(f"тест корпуса турнира {len(T)}; тест ALL-UZ {len(AT)}; тест корпуса ∩ тест ALL-UZ {len(T & AT)}; "
      f"счёт отбора {len(S)} (⊂ тест ALL-UZ: {S <= AT}); тест корпуса ∩ счёт отбора {len(T & S)} ({100 * len(T & S) / len(T):.1f} % теста "
      f"корпуса); записей счёта не из теста корпуса {len(S - T)}")
for f in sorted(tf, key=code):
    t = set(loso["folds"][f]["test"])
    print(f"  {code(f)}: тест корпуса {len(t)}, из них в тесте ALL-UZ {len(t & AT)}, в счёте отбора {len(t & S)}")

print("\n== (3) Э2 турнира: 8 рычагов, валидация П, micro top-1 на best.pt, затравка 48")
P5 = {s: json.loads((OM / f"splits/{s}_p5.json").read_text()) for s in ("slovo", "bukva")}
CELLS = [(s, f"fold{k}") for s in ("slovo", "bukva") for k in range(1, 6)]
E2 = {"v0": None, "in_u02s": "U02-1", "in_u02c": "U02-2", "in_u01a": "U01a", "in_u04": "U04", "in_u01b": "U01b",
      "in_r2": "r2", "in_r3": "r3", "in_r4": "r4"}
EA, EIDS, EROWS = {}, {}, {}
for arm in E2:
    EA[arm], EIDS[arm] = {}, {}
    lev, misc = set(), set()
    for s, f in CELLS:
        d = RU / f"uzsohn_e2_{s}_{arm}" / f / "seed48"
        m = json.loads((d / "metrics.json").read_text())
        r = rows(d / "predictions_val.csv")
        a = acc(r)
        assert abs(a - m["top1"]) < 1e-12 and m["score_on"] == "val" and m["seed"] == 48 and m["init"] is None
        rb = rows(d / "predictions_best_val.csv")
        assert [x["sample_id"] for x in rb] == [x["sample_id"] for x in r] and acc(rb) == a, "best_val != val"
        ids = {x["sample_id"] for x in r}
        fo = P5[s]["folds"][f]
        assert ids == set(fo["val"]) and not ids & set(fo["train"]) and not ids & set(fo["test"]), (arm, s, f)
        assert {x["dataset"] for x in r} == {s}, {x["dataset"] for x in r}
        assert not any(p.name.startswith(("predictions", "probs", "logits")) and not p.stem.endswith("_val") for p in d.iterdir())
        EA[arm][(s, f)] = 100 * a
        EIDS[arm][(s, f)] = ids
        EROWS.setdefault(arm, {})[(s, f)] = [(x["signer_id"], int(x["correct"])) for x in r]
        lev.add((tuple(m["input"]), tuple(m.get("variant") or ()), bool(m["flags"]["part_tokens"]), bool(m.get("ema")),
                 bool(m.get("balanced")), bool(m["flags"]["cos_head"])))
        misc.add((m["epochs"], m["steps_run"] == m["steps"], m["limit_train"]))
    print(f"{arm:8s} (input, variant, part_tokens, ema, balanced, cos_head) = {sorted(lev)}; (эпох, полный бюджет, limit) = {sorted(misc)}")
for c in CELLS:
    assert all(EIDS[a][c] == EIDS["v0"][c] for a in E2)
print("записи валидации одинаковы у всех 9 тегов в каждой ячейке; только записи своего набора; val ⊂ val фолда, ∩ train = ∩ test = ∅")
for arm, step in E2.items():
    if not step:
        continue
    dl = {c: EA[arm][c] - EA["v0"][c] for c in CELLS}
    diff = sum(dl.values()) / 10
    better = sum(x > 0 for x in dl.values())
    j = json.loads((DEC / f"decide_e2_{step}.json").read_text())
    mj = j["micro"]
    same = (round(diff, 3) == mj["diff"] and f"{better}/10" == mj["better"] and j["current"] == "v0" and j["levers_current"] == []
            and all(round(dl[(s, f)], 2) == mj["per_cell"][f"{s}/{f}"] for s, f in CELLS))
    print(f"{step:6s} Δ̄ {diff:+.3f} лучше {better}/10 принят={diff >= j['threshold'] and better >= 6} | decide_e2: Δ̄ {mj['diff']:+.3f} "
          f"{mj['better']} accepted={j['accepted']} поверх {j['current']} {j['levers_current']} → {j['levers_candidate']} — совпало: {same}")

print("\n== (3б) Валидация П и тест турнира на Slovo/Bukva (валидация фолда k — исполнители теста других фолдов)")
for s in ("slovo", "bukva"):
    fo = P5[s]["folds"]
    TS = set().union(*(set(fo[f]["test"]) for f in fo))
    VS = set().union(*(set(fo[f]["val"]) for f in fo))
    print(f"{s}: тест (все 5 фолдов) {len(TS)}, валидация (объединение) {len(VS)}, из неё в тесте {len(VS & TS)} "
          f"({100 * len(VS & TS) / len(TS):.1f} % теста); тест ∩ валидация своего фолда: "
          f"{sum(len(set(fo[f]['test']) & set(fo[f]['val'])) for f in fo)}")

print("\n== (4) Э2: справочно macro по исполнителям валидации и печать «без группы j» (свой пересчёт против decide_e2_*.json)")
groups = P5["slovo"]["groups"]   # исполнитель Slovo → группа теста (фолд = группа + 1)


def cells(arm: str, drop=frozenset(), macro: bool = False) -> dict:
    out = {}
    for c, r in EROWS[arm].items():
        by = {}
        for sg, ok in r:
            if sg not in drop:
                by.setdefault(sg, []).append(ok)
        if by:
            out[c] = 100 * (sum(sum(v) / len(v) for v in by.values()) / len(by) if macro
                            else sum(sum(v) for v in by.values()) / sum(len(v) for v in by.values()))
    return out


def row(a: dict, b: dict):
    d = [b[c] - a[c] for c in a]
    return sum(d) / len(d), sum(x > 0 for x in d), len(d)


for arm, step in E2.items():
    if not step:
        continue
    j = json.loads((DEC / f"decide_e2_{step}.json").read_text())
    dm, bm, nm = row(cells("v0", macro=True), cells(arm, macro=True))
    ok_m = round(dm, 3) == j["macro_ref"]["diff"] and f"{bm}/{nm}" == j["macro_ref"]["better"]
    wg = []
    for g in range(1, 6):
        drop = frozenset(sg for sg, gg in groups.items() if gg == g - 1)
        d, b, n = row(cells("v0", drop), cells(arm, drop))
        acc_g = d >= j["threshold"] and b >= 6
        wg.append(f"g{g}: {d:+.3f} {b}/{n}{' ПРИНЯТ' if acc_g else ''}")
        assert round(d, 3) == j["without_group"][str(g)]["diff"] and acc_g == j["without_group"][str(g)]["accepted"], (step, g)
    print(f"{step:6s} macro по исп. {dm:+.3f} {bm}/{nm} (= decide: {ok_m}) | без группы: {'; '.join(wg)}")
