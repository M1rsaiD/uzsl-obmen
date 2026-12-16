"""Числа в новых строках EN против RU (src, f36e0f0 → b72fdd9, та же строка файла). Только чтение."""
import re
from collections import Counter

from v_common import OB, git, out

files = ["01_front_intro.md", "02_data_protocols.md", "03_models.md", "04_results.md", "05_discussion_end.md"]


def changed(lang, f):
    d = git("diff", "-U0", "f36e0f0", "b72fdd9", "--", f"stat1/src/{lang}/{f}", repo=OB)
    ln = set()
    for m in re.finditer(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", d, re.M):
        a, n = int(m.group(1)), int(m.group(2) or 1)
        ln |= set(range(a, a + n))
    return ln


def nums(s, ru):
    s = s.replace("−", "-").replace("−", "-")
    s = re.sub(r"\[@[^\]]*\]", "", s)  # ссылки
    s = re.sub(r"\$[^$]*\$", lambda m: m.group(0).replace("\\cdot10^{", "e").replace("}", ""), s)
    if ru:
        s = re.sub(r"(?<=\d)[   ](?=\d{3}\b)", "", s)  # 20 000 → 20000
        s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    else:
        s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    return Counter(re.findall(r"\d+(?:\.\d+)?", s))


tot = bad = 0
for f in files:
    en = (OB / "stat1/src/en" / f).read_text(encoding="utf-8").split("\n")
    ru = (OB / "stat1/src/ru" / f).read_text(encoding="utf-8").split("\n")
    for i in sorted(changed("en", f) | changed("ru", f)):
        if i > len(en) or i > len(ru) or not en[i - 1].strip():
            continue
        a, b = nums(en[i - 1], False), nums(ru[i - 1], True)
        tot += 1
        if a != b:
            bad += 1
            out(f"{f}:{i}: только EN {dict(a - b)} | только RU {dict(b - a)}")
out(f"новых непустых строк: {tot}; с расхождением чисел: {bad}")
