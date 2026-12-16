# к3 0078: приёмка выгрузки 0114 п. А — каждый вектор даёт ровно top1 своей строки turnir_summary.csv / eq_k.
# Запуск: python3 priemka_vektorov_k3.py <папка выгрузки> <turnir_summary.csv> <turnir_summary_eq_k.csv>
# top1 = 100 · среднее по исполнителям (кроме «other») среднего value по записям исполнителя — как acc_ci стенда (macro).
import csv, gzip, sys
from collections import defaultdict
from pathlib import Path

KEY = ("dataset", "model", "kind", "members", "recipe", "condition")

def macro(path):
    by = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            assert r["rec"].strip() and r["signer"].strip(), (path, r)
            by[r["signer"]].append(float(r["value"]))
    s = [sum(v) / len(v) for k, v in by.items() if k != "other"]
    return 100 * sum(s) / len(s), len(s), sum(map(len, by.values()))

def main(root, *csvs):
    root, bad, n = Path(root), [], 0
    for c in csvs:
        sub = "eq_k" if "eq_k" in Path(c).name else "summary"
        for r in csv.DictReader(open(c, encoding="utf-8")):
            p = root / "vectors" / sub / ("/".join(r[k] for k in KEY) + ".csv.gz")
            n += 1
            if not p.exists():
                bad.append(f"нет файла: {p}"); continue
            m, ns, nr = macro(p)
            if abs(m - float(r["top1"])) > 0.0006:
                bad.append(f"{p}: macro {m:.4f} ≠ top1 {r['top1']} (исполнителей {ns}, записей {nr})")
    print(f"строк: {n}, расхождений: {len(bad)}")
    for b in bad[:40]: print("✗", b)
    return not bad

if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        import tempfile
        t = Path(tempfile.mkdtemp()); v = t / "vectors/summary/UzSL/A1/single/1/native/transfer.csv.gz"; v.parent.mkdir(parents=True)
        with gzip.open(v, "wt", encoding="utf-8") as f:
            f.write("rec,signer,value\n0,S01,1\n1,S01,0\n2,S02,1\n3,other,0\n")  # S01 0,5; S02 1 → 75,000; other вне macro
        s = t / "s.csv"; s.write_text("dataset,model,kind,members,recipe,condition,top1\nUzSL,A1,single,1,native,transfer,75.0\n", encoding="utf-8")
        assert main(t, s)
        s.write_text("dataset,model,kind,members,recipe,condition,top1\nUzSL,A1,single,1,native,transfer,62.5\n", encoding="utf-8")
        assert not main(t, s)
        print("selftest ok")
    else:
        sys.exit(0 if main(*sys.argv[1:]) else 1)
