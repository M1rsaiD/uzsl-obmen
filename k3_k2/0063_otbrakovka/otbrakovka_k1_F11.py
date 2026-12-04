# к1 0165: (А) рост шумовой дисперсии затравок при (1); (Б) ожидание при (1) и (2), если отказ зависит от точности.
# Допущения (уровень 7, из обмена): 5 фолдов × 5 затравок на ячейку; в ячейке отбраковано 1–3 прогона.
import itertools, numpy as np
F, S = 11, 5

def ratio(k):  # дисперсия шума затравок у среднего по фолдам (среднее затравок внутри фолда) / без потерь
    return sum(1 / x for x in k) / (F / S)

print("(А) потеряно в ячейке -> худшая и лучшая раскладка по фолдам: рост дисперсии, рост ширины ДИ (верхняя граница)")
for lost in (1, 2, 3):
    ks = {tuple(sorted(S - np.bincount(c, minlength=F))) for c in itertools.product(range(F), repeat=lost)}
    r = sorted(ratio(k) for k in ks)
    print(f"  {lost}: дисперсия ×{r[-1]:.3f}..×{r[0]:.3f}; ширина ×{r[-1]**.5:.3f}..×{r[0]**.5:.3f}")

# (Б) точность прогона a = mu_f + e, e ~ N(0,1) в единицах σ затравок; отказ тем вероятнее, чем ниже e (худший случай).
rng = np.random.default_rng(0)
def p_fail(e, beta): return 1 / (1 + np.exp(-(np.log(0.12 / 0.88) - beta * e)))  # 12 % ≈ 3 из 25
def draw_pass(n, beta):  # повтор «до прохождения»: условное распределение e | прошёл
    out = []
    while len(out) < n:
        e = rng.standard_normal(4 * n + 8); out += list(e[rng.random(e.size) > p_fail(e, beta)])
    return np.array(out[:n])
N = 20000
for beta in (0.0, 1.0, 2.0):
    v1, v2 = [], []
    for _ in range(N):
        e = rng.standard_normal((F, S)); ok = rng.random((F, S)) > p_fail(e, beta)
        if ok.any(1).all(): v1.append(np.mean([e[f][ok[f]].mean() for f in range(F)]))
        e2 = e.copy(); e2[~ok] = draw_pass((~ok).sum(), beta); v2.append(e2.mean())
    v1, v2 = np.array(v1), np.array(v2)
    print(f"(Б) beta={beta}: смещение (1) {v1.mean():+.3f}σ, (2) {v2.mean():+.3f}σ; SD (1) {v1.std():.3f}σ, (2) {v2.std():.3f}σ")
    assert abs(v1.mean() - v2.mean()) < 0.01  # оба условны на «прошёл»: ожидания равны
