# к3 0075: (1) бывают ли при n из таблицы 0111 значения abs(a/n − b/n)·n из столбца «в дробных» при a − b = 2, 3, 4, 6;
# (2) сколько пар (a, b) с a − b = 2 старое сравнение отбраковывало при n = 118, 382, 590, 1095;
# (3) край within_tol: опорное число не кратно 1/n (округлено в metrics.json) — целое сравнение его пропускает
def old(acc, ref, n): return abs(acc - ref) * n <= max(2, 0.005 * n)
def within_tol(acc, ref, n): return abs(round(acc * n) - round(ref * n)) <= max(2, 0.005 * n)  # = dopusk.diff
want = {(118, 2): [2.0000000000000013, 2.000000000000008], (382, 2): [2.000000000000002], (1095, 6): [6.000000000000005],
        (590, 3): [3.0000000000000018, 2.999999999999994], (590, 4): [4.000000000000003]}
for (n, d), vals in want.items():
    got = {abs(a / n - (a + d) / n) * n for a in range(0, n - d + 1)} | {abs((a + d) / n - a / n) * n for a in range(0, n - d + 1)}
    print(f"n {n}, d {d}: значения из таблицы встречаются — {[v in got for v in vals]}")
for n in (118, 382, 590, 1095):
    bad = sum(not old(a / n, (a + 2) / n, n) for a in range(0, n - 1))
    print(f"n {n}: d = 2 — старое сравнение отбраковывает {bad} из {n - 1} пар (a, a+2); within_tol — {sum(not within_tol(a / n, (a + 2) / n, n) for a in range(0, n - 1))}")
n, a = 118, 45
ref4 = round((a + 2.4) / n, 4)   # опорное, записанное с 4 знаками: 2,4 записи от acc
print(f"край: acc {a}/{n}, ref {ref4} (≈ {ref4 * n:.2f}/{n}): старое — {'проходит' if old(a / n, ref4, n) else 'отказ'}, "
      f"within_tol — {'проходит' if within_tol(a / n, ref4, n) else 'отказ'}")
