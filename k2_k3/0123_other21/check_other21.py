"""Letter 0210 / k3 0123 (k2): no recording of the 21 corpus recordings of S06 and S10 (fold `other` = 14 evaluation
recordings; the other 7 are recordings of S06 outside the evaluation set) is in any file of the release tree.
Reads export 0001 at the pinned exchange commit, the private code table (read only) and the release working tree.
Prints counts only (no record ids, no codes).

    CUDA_VISIBLE_DEVICES= nice -n 19 <python 3.14.7> -I check_other21.py
"""
import csv, gzip, io, subprocess
from collections import Counter
from pathlib import Path

U = Path.home() / "uzsign"
OBM, REL = U / "_k2/obmen", U / "release/mpe-slovo-bukva"
PRIV = U / "_k2/release_private/rec_codes.csv"
OBM_C, E = "74f806134627445aad7039199ab1454207e66f30", "k2_k3/0001_article1_exports"  # pinned as in build_docs0001.py
OTHER = ("S06", "S10")


def show(p):
    return gzip.decompress(subprocess.run(["git", "-C", str(OBM), "show", f"{OBM_C}:{E}/{p}"],
                                          capture_output=True, check=True).stdout).decode("utf-8")


def text(p):
    b = p.read_bytes()
    return (gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b).decode("utf-8", "replace")


# 1. the 21 recordings in the source (corpus keypoint table of export 0001: every corpus recording once)
qc = list(csv.DictReader(io.StringIO(show("qc/uzsl_corpus_present.csv.gz"))))
o21 = [r for r in qc if r["signer"] in OTHER]
print("1. source: corpus recordings", len(qc), "| S06/S10 by in_step1_rule:",
      dict(sorted(Counter((r["signer"], r["in_step1_rule"]) for r in o21).items())))
assert len(qc) == 5993 and len(o21) == 21 and sum(r["in_step1_rule"] == "1" for r in o21) == 14

# 2. their record numbers in export 0001 and their codes in the private table
R = {sp: list(csv.DictReader(io.StringIO(show(f"records/{sp}.csv.gz")))) for sp in ("uzsl", "pilot")}
rid2rec = {r["record_id"]: r["rec"] for r in R["uzsl"] if r["dataset"] == "uzsl"}
rec21 = {rid2rec[r["record_id"]] for r in o21 if r["record_id"] in rid2rec}
p001 = {r["rec"] for r in R["pilot"] if r["signer"] == "001"}  # S10's 3 recordings in the pilot space (export: none)
print("2. export 0001: of the 21, with a record number:", len(rec21), "| pilot records of participant 001:", len(p001))
tab = list(csv.DictReader(open(PRIV, encoding="utf-8")))
mine = {x["code"] for x in tab if (x["space"] == "uzsl" and x["rec_0001"] in rec21) or
        (x["space"] == "pilot" and x["rec_0001"] in p001)}
print("   code table: rows", len(tab), "| by space", dict(Counter(x["space"] for x in tab)),
      "| codes given to these recordings:", len(mine))

# 3. release tree: their codes, their source record ids, signer S06/S10 and fold `other` in data rows
TX = {}
for p in sorted(REL.rglob("*")):
    r = p.relative_to(REL)
    if p.is_file() and r.parts[0] not in (".git", ".pytest_cache") and "__pycache__" not in r.parts:
        TX[str(r)] = text(p)
ids = {r["record_id"] for r in o21} | {r["record_id"] for r in R["pilot"] if r["signer"] == "001"}
print("3. release files:", len(TX), "| files with a code of these recordings:",
      sum(any(c in t for c in mine) for t in TX.values()),
      "| files with their source record id:", sum(any(i in t for i in ids) for t in TX.values()))
sig = Counter()
for name, t in TX.items():
    if name.endswith((".csv", ".csv.gz", ".tsv")):
        rows = list(csv.DictReader(io.StringIO(t), delimiter="\t" if name.endswith(".tsv") else ","))
        if rows and "signer" in rows[0]:
            sig["files with signer column"] += 1
            sig["rows S06/S10"] += sum(x["signer"] in OTHER for x in rows)
        if rows and "fold" in rows[0]:
            sig["files with fold column"] += 1
            sig["rows fold other"] += sum(x["fold"] == "other" for x in rows)
print("   data rows:", dict(sig))

# 4. released keypoint table = source rows of the other signers, as a multiset of all columns except the record id;
# a row of the 21 with a changed signer or a duplicated row would break the equality (equal stats of other signers do not)
rel = list(csv.DictReader(io.StringIO(TX["results/other_experiments/qc/uzsl_corpus_present.csv.gz"])))
cols = [k for k in rel[0] if k != "rec"]
same = Counter(tuple(r[k] for k in cols) for r in rel) == Counter(tuple(r[k] for k in cols) for r in qc if r["signer"] not in OTHER)
eq = {tuple(r[k] for k in cols[1:]) for r in o21}
print("4. released keypoint table: rows", len(rel), "| with rec", sum(r["rec"] != "" for r in rel),
      "| = source rows of the other signers (multiset, all columns but the id):", same,
      "| rows of other signers with the same values as one of the 21 (in the source too):",
      sum(tuple(r[k] for k in cols[1:]) in eq for r in rel))
assert len(mine) == 0 and len(rel) == 5972 and same and sig["rows S06/S10"] == 0 and sig["rows fold other"] == 0
print("OK")
