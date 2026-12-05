# к1 0176: допуск М10 «d ≤ max(2 записи; 0,5 % n)» — где ошибается дробное сравнение старого кода и within_tol 6fcc6d9.
from fractions import Fraction
def rule(d, n): return d <= 2 or 200 * d <= n                       # точное правило в целых числах
def old(acc, ref, n): return abs(acc - ref) * n <= max(2, 0.005 * n)  # m10_cache.py:61 до правки
def new(acc, ref, n): return abs(round(acc * n) - round(ref * n)) <= max(2, 0.005 * n)  # within_tol, 6fcc6d9
bad_old = bad_new = 0; ex_old = ex_new = None
for n in range(30, 3001):
    for d in range(0, 12):
        for k in (0, n // 3, n // 2, n - d):          # несколько уровней точности
            if k + d > n: continue
            acc, ref = k / n, (k + d) / n
            r = rule(d, n)
            if old(acc, ref, n) != r: bad_old += 1; ex_old = ex_old or (n, d, k)
            if new(acc, ref, n) != r: bad_new += 1; ex_new = ex_new or (n, d, k)
print(f"n 30–3000, d 0–11: старый код ошибается в {bad_old} случаях (пример n, d, k = {ex_old}); within_tol — в {bad_new} (пример {ex_new})")
# граница 0,5 % n: n кратно 200 → допуск ровно целый
for n in (200, 400, 600, 1000, 1400, 2200):
    print(f"n = {n}: 0.005*n = {0.005 * n!r}, n/200 = {Fraction(n, 200)}; d = {n // 200}: rule {rule(n // 200, n)}, within_tol {new(0.0, (n // 200) / n, n)}")
# в какую сторону ошибается старый код: только лишняя отбраковка или бывает и лишний пропуск
strict = lenient = 0
for n in range(30, 3001):
    for d in range(0, 12):
        for k in (0, n // 3, n // 2, n - d):
            if k + d > n: continue
            o, r = old(k / n, (k + d) / n, n), rule(d, n)
            strict += (r and not o); lenient += (o and not r)
print(f"старый код: лишняя отбраковка {strict}, лишний пропуск {lenient} → прошедшие прогоны правка не меняет" if lenient == 0 else f"старый код: лишняя отбраковка {strict}, лишний пропуск {lenient}")
