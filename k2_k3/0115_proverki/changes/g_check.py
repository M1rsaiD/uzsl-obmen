"""0202, пункт (г) письма к3 0080: изменения UzSohn.
Пересчёт из файлов предсказаний (не из metrics.json / decide_*.json) решений:
  (1) этапов 1–2 UzSohn (5 плеч на V_k LOSO ALL-UZ) и сверка с runs/UZSOHN/decide_uzsohn_sel_alluz_in_*.json;
  (2) пересечения записей V_k (счёт отбора) с тестом корпуса турнира (uzsl_loso.json);
  (3) Э2 турнира (8 рычагов, валидация протокола П Slovo + Bukva) и сверка с runs/UZSOHN/decide_e2_*.json.
Только чтение. Печать — только коды S.. и числа (названия фолдов/источников и ID записей не печатаются)."""
import csv
import json
from pathlib import Path

import numpy as np

H = Path.home() / "uzsign"
OM = H / "osnovnaya_model"
RUNS, DEC = OM / "runs/UzSohn", OM / "runs/UZSOHN"
CODE = json.loads((H / "uzsign_ai_v2/data/signer_codes.local.json").read_text())["signers"]   # фолд → код S..
THR, MIN_BETTER = max(1.0, 1.0081957667939179), 6   # uzsohn_sel.py:34–36; предрег. UzSohn разд. 3; поправка 4, 22.4


def rows(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def judge(a: dict, b: dict):
    d = {k: b[k] - a[k] for k in a}
    diff = float(np.mean(list(d.values())))
    better = sum(x > 0 for x in d.values())
    return d, diff, better, diff >= THR and better >= MIN_BETTER


# ---------------- (1) этапы 1–2 UzSohn: V_k в LOSO ALL-UZ ----------------
A = json.loads((H / "uzsign_ai_v2/splits/uzsl_allz_loso.json").read_text())["folds"]
FOLDS = sorted(A)
A_test = {f: set(A[f]["test"]) for f in FOLDS}


def vk(tag: str):
    sc, ids, vof = {}, {}, {}
    for f in FOLDS:
        d = RUNS / tag / f / "seed48"
        m = json.loads((d / "metrics.json").read_text())
        r = rows(d / "predictions.csv")
        v = m["inner_val"]
        assert m["mode"] == "all" and m["seed"] == 48 and v != f and m["set"] == "alluz", (tag, CODE[f])
        s = {x["sample_id"] for x in r}
        assert len(s) == len(r) == m["n_test"] and s <= A_test[v], (tag, CODE[f], "счёт не на тесте фолда V_k")
        assert not (s & A_test[f]), (tag, CODE[f], "S_k в счёте своего фолда")
        acc = float(np.mean([int(x["correct"]) for x in r]))
        assert abs(acc - m["top1"]) < 1e-12, (tag, CODE[f])
        sc[f], ids[f], vof[f] = 100 * acc, s, v
    return sc, ids, vof, m.get("input")


print("=== (1) Этапы 1–2 UzSohn: отбор на V_k LOSO ALL-UZ (затравка 48, 1 прогон на фолд)")
c_sc, c_ids, c_vof, c_inp = vk("uzsohn_sel_alluz_v0")
print(f"контроль (Sohn, вход {c_inp}): macro по 10 V_k = {np.mean(list(c_sc.values())):.3f}")
print("порядок S_k → V_k:", ", ".join(f"{CODE[f]}→{CODE[c_vof[f]]} ({len(c_ids[f])})" for f in FOLDS),
      f"| записей V_k всего {sum(len(s) for s in c_ids.values())}")
for idea, tok, dfile in [("U02-1", "u02s", "u02s"), ("U02-2", "u02c", "u02c"), ("U01a", "u01a", "u01a"),
                         ("U04", "u04", "u04"), ("U01b", "u01b", "u01b")]:
    sc, ids, vof, inp = vk(f"uzsohn_sel_alluz_in_{tok}")
    assert vof == c_vof and all(ids[f] == c_ids[f] for f in FOLDS), (idea, "другие V_k или записи, чем у контроля")
    assert inp == [tok], (idea, inp)   # одно изменение на плечо
    d, diff, better, ok = judge(c_sc, sc)
    j = json.loads((DEC / f"decide_uzsohn_sel_alluz_in_{dfile}.json").read_text())
    same = (abs(j["diff"] - round(diff, 3)) < 1e-9 and j["better"] == f"{better}/10" and j["accepted"] == ok
            and j["current"] == "uzsohn_sel_alluz_v0")
    print(f"{idea} (вход {inp}) против {j['current'].replace('uzsohn_sel_alluz_', '')}: macro {np.mean(list(sc.values())):.3f}, "
          f"Δ {diff:+.3f}, лучше {better}/10, принят {ok} | decide_*.json: Δ {j['diff']:+.3f}, {j['better']}, "
          f"принят {j['accepted']} → {'совпало' if same else 'РАСХОЖДЕНИЕ'}")
    print("   Δ_k по V_k:", ", ".join(f"{CODE[vof[f]]} {d[f]:+.2f}" for f in sorted(FOLDS, key=lambda f: CODE[vof[f]])))

# ---------------- (2) V_k против теста корпуса турнира ----------------
print("\n=== (2) Записи V_k (счёт отбора этапов 1–2) против теста корпуса турнира")
T = json.loads((H / "uzsign_ai_v2/splits/uzsl_loso.json").read_text())
mt = T["min_test"]
ev = [f for f in T["folds"] if len(T["folds"][f]["test"]) >= mt]
T_test = set().union(*(T["folds"][f]["test"] for f in ev))
T_all = set().union(*(T["folds"][f]["test"] for f in T["folds"]))
AT = set().union(*A_test.values())
V = set().union(*c_ids.values())
print(f"корпус турнира: фолдов {len(T['folds'])}, в оценке (тест ≥ {mt}) {len(ev)}: коды {sorted(CODE[f] for f in ev)}; "
      f"вне оценки: {sorted(CODE.get(f, "без кода") + ' (' + str(len(T['folds'][f]['test'])) + ')' for f in T['folds'] if f not in ev)}")
print(f"тест корпуса турнира (10 фолдов оценки): {len(T_test)} записей; тест ALL-UZ: {len(AT)}; тест турнира в тесте ALL-UZ: "
      f"{len(T_test & AT)}")
print(f"записей V_k в счёте отбора (контроль): {len(V)}; из них в тесте корпуса турнира: {len(V & T_test)}; "
      f"тест корпуса турнира в V_k: {len(T_test & V)} из {len(T_test)} ({100 * len(T_test & V) / len(T_test):.1f} %)")
for f in sorted(ev, key=lambda f: CODE[f]):
    t = set(T["folds"][f]["test"])
    print(f"   {CODE[f]}: тест турнира {len(t)}, из них в V_k отбора {len(t & V)}")
assert {CODE[f] for f in ev} == {CODE[v] for v in c_vof.values()}, "исполнители теста турнира ≠ исполнители V_k"

# ---------------- (3) Э2 турнира: валидация протокола П, 10 ячеек ----------------
print("\n=== (3) Э2 турнира: 8 рычагов, валидация протокола П (Slovo, Bukva × 5 фолдов), micro top-1 на best.pt")
SP = {s: json.loads((OM / f"splits/{s}_p5.json").read_text())["folds"] for s in ("slovo", "bukva")}
CELLS = [f"{s}/fold{k}" for s in ("slovo", "bukva") for k in range(1, 6)]


def e2(suf: str):
    out, nval, info = {}, {}, None
    for c in CELLS:
        s, f = c.split("/")
        d = RUNS / f"uzsohn_e2_{s}_{suf}" / f / "seed48"
        m = json.loads((d / "metrics.json").read_text())
        assert m["score_on"] == "val" and m["mode"] == "fold" and m["seed"] == 48 and m["init"] is None, (suf, c)
        assert not [p for p in d.iterdir() if p.name.startswith(("predictions", "probs", "logits")) and not p.stem.endswith("_val")]
        r = rows(d / "predictions_val.csv")
        ids = {x["sample_id"] for x in r}
        assert {x["dataset"] for x in r} == {s}, (suf, c, "в валидации чужой набор (корпус?)")
        sp = SP[s][f]
        assert ids <= set(sp["val"]) and not ids & set(sp["test"]) and not ids & set(sp["train"]), (suf, c)
        acc = float(np.mean([int(x["correct"]) for x in r]))
        assert abs(acc - m["top1"]) < 1e-12, (suf, c)
        out[c], nval[c] = 100 * acc, len(ids)
        lev = (tuple(m.get("input") or ()), tuple(m.get("variant") or ()), m.get("ema"), m.get("balanced"),
               m["flags"].get("part_tokens"), m["flags"].get("cos_head"))
        assert info in (None, lev), (suf, c, "разный набор рычагов в ячейках")
        info = lev
    return out, nval, info


c0, n0, i0 = e2("v0")
print(f"контроль Sohn (затравка 48): micro по 10 ячейкам = {np.mean(list(c0.values())):.3f}; записей валидации в ячейках: "
      + ", ".join(f"{c} {n0[c]}" for c in CELLS))
for step, suf in [("U02-1", "in_u02s"), ("U02-2", "in_u02c"), ("U01a", "in_u01a"), ("U04", "in_u04"), ("U01b", "in_u01b"),
                  ("r2", "in_r2"), ("r3", "in_r3"), ("r4", "in_r4")]:
    sc, nv, lev = e2(suf)
    assert nv == n0, (step, "другие записи валидации")
    d, diff, better, ok = judge(c0, sc)
    j = json.loads((DEC / f"decide_e2_{step}.json").read_text())
    same = (j["current"] == "v0" and abs(j["micro"]["diff"] - round(diff, 3)) < 1e-9 and j["micro"]["better"] == f"{better}/10"
            and j["accepted"] == ok)
    print(f"{step}: рычаги прогона (input, variant, ema, balanced, part_tokens, cos_head) = {lev}; против {j['current']}: "
          f"Δ̄ {diff:+.3f}, лучше {better}/10, принят {ok} | decide_e2: Δ̄ {j['micro']['diff']:+.3f}, {j['micro']['better']}, "
          f"принят {j['accepted']} → {'совпало' if same else 'РАСХОЖДЕНИЕ'}")

# доля теста Slovo / Bukva, лежащая в валидации других фолдов (поправка 4, 22.7: 37,1 % и 32,0 %)
for s in ("slovo", "bukva"):
    te = set().union(*(set(v["test"]) for v in SP[s].values()))
    va = set().union(*(set(v["val"]) for v in SP[s].values()))
    print(f"{s}: тест (5 фолдов) {len(te)} записей, из них в валидации какого-либо фолда {len(te & va)} ({100 * len(te & va) / len(te):.1f} %)")
done = (OM / "runs/UzSohn_E2.done")
print(f"\nruns/UzSohn_E2.done: размер {done.stat().st_size} байт (пусто = принято ничего, turnir_e2_chain.sh:235)")
