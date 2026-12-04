"""к2 0193: опись заморозки (П23, поправка 4) → reports/TURNIR_freeze_opis.md. Из metrics.json читаются только ключи code/seed;
чисел теста нет. Время — mtime metrics.json (или probs.npz / predictions.csv). Запуск из osnovnaya_model."""
import csv, hashlib, json, os, subprocess, sys, time
from collections import Counter
from pathlib import Path
sys.argv = ["x"]; sys.path.insert(0, "scripts")
import turnir_eval as te  # noqa: E402

# коммиты master по времени (первый родитель) — для прогонов, чей metrics.json коммита не пишет (их код группы 2, M11)
LOG = [(int(t), h[:7]) for h, t in (x.split() for x in subprocess.run(["git", "log", "--first-parent", "--format=%H %ct", "master"],
                                                                         capture_output=True, text=True).stdout.split("\n") if x)]


def by_time(ts: float) -> str:
    return next((h for t, h in LOG if t <= ts), "—") + " (по времени)"


def commit(d: Path) -> str:
    """Коммит обучения без чисел теста: code / git_commit / git_osnovnaya_model / code_blobs; иначе — HEAD master на время файла."""
    m = d / "metrics.json"
    j = json.loads(m.read_text()) if m.is_file() else {}
    c = j.get("code")
    if isinstance(c, dict) and isinstance(c.get("osnovnaya_model"), dict):
        o = c["osnovnaya_model"]
        return str(o.get("commit", "—"))[:7] + (" dirty" if str(o.get("dirty")) == "True" else "")
    for k in ("git_commit", "git_osnovnaya_model"):
        if j.get(k):
            v = j[k]
            return (str(v.get("commit", v)) if isinstance(v, dict) else str(v))[:7]
    if j.get("code_blobs"):
        return "блобы G3 " + hashlib.sha256(json.dumps(j["code_blobs"], sort_keys=True).encode()).hexdigest()[:8]
    f = next((d / n for n in ("metrics.json", "probs.npz", "predictions.csv") if (d / n).is_file()), None)
    return by_time(f.stat().st_mtime) if f else "—"

rej = {str(Path(r[2]).resolve()) for r in csv.reader(open("runs/TURNIR/export_failed.tsv"), delimiter="\t")}
rows, seen = [], set()
for c in te.C:
    for d in te.src_dirs(c):
        if d in seen:
            continue
        seen.add(d)
        f = next((d / n for n in ("metrics.json", "probs.npz", "predictions.csv") if (d / n).is_file()), None)
        if f is None:
            continue
        t = time.strftime("%Y-%m-%d %H:%M", time.localtime(f.stat().st_mtime))
        rel = os.path.relpath(d, te.ROOT.parent)
        rows.append((f"{c['ds']}/{c['model']}/{c['recipe']}/{c['cond']}", rel, f.name, t, commit(d),
                     "отбракован (П1)" if str(d) in rej else ""))
rows.sort()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
L = ["# Опись заморозки турнира (П23, поправка 4)", "",
     f"Составлена {time.strftime('%Y-%m-%d %H:%M')} скриптом к2 (`_k2/letters/0193/make_opis.py`) на HEAD `{head}`. Чисел теста нет: из `metrics.json`",
     "читались только `code` и `seed`; время — изменения файла.", "",
     f"## 1. Прогоны-источники ячеек стенда ({len(rows)})", "",
     "| ячейка | каталог | файл | время | коммит | пометка |", "|---|---|---|---|---|---|"]
L += [f"| {a} | `{b}` | {f} | {t} | {k} | {p} |" for a, b, f, t, k, p in rows]
L += ["", "## 2. Сводка", "", f"- по коммитам обучения: {dict(Counter(r[4] for r in rows).most_common())}",
      f"- отбраковано при выгрузке (источники ячеек): {sum(bool(r[5]) for r in rows)}", "",
      "## 3. Файлы таблиц M13 и прочее (22.1, П23)", ""]
for p in ["reports/m13_tables.md", "reports/M13_report.md", "reports/M13_report_auto.md", "reports/m13_cost.json", "reports/m13_cost_force.json",
          "reports/m13_e0_check.json", "reports/UZSOHN_stage2.md", "cache/UZSOHN/uzsl_pose.npz", "runs/TURNIR/export_failed.tsv"]:
    q = Path(p)
    if q.exists():
        st = q.stat()
        L.append(f"- `{p}` — изм. {time.strftime('%Y-%m-%d %H:%M', time.localtime(st.st_mtime))}, {st.st_size} Б, sha256 `{sha(q)[:16]}…`, в git: "
                 + ("да" if subprocess.run(["git", "ls-files", "--error-unmatch", p], capture_output=True).returncode == 0 else "нет"))
npz = sorted(te.PRED.rglob("*.npz"))
L += ["", f"## 4. Входы стенда — `runs/TURNIR/preds/**/*.npz` ({len(npz)}; sha256, к3 0067 п. 2)", "", "| файл | sha256 |", "|---|---|"]
L += [f"| `{q.relative_to(te.PRED)}` | `{sha(q)}` |" for q in npz]
Path("reports/TURNIR_freeze_opis.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("строк описи:", len(rows), "; отбраковано:", sum(bool(r[5]) for r in rows))
print(Counter(r[4] for r in rows).most_common(12))
