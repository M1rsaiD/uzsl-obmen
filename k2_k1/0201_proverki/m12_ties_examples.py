"""0179: примеры ничьих, которые код M12 засчитал «хуже» (точная доля, N_s, repr двух float). Без имён исполнителей.
CUDA_VISIBLE_DEVICES= nice -n 19 <python 3.14.7> -B m12_ties_examples.py
"""
import json

from m12_ties_k2 import M3, M4, T, exact


def show(name, A, Bd):
    fa, fb = T.signer_acc(T.model(A)), T.signer_acc(T.model(Bd))
    (ea, na, _, _), (eb, _, _, _) = exact(A), exact(Bd)
    ex = [(na[s], str(ea[s]), repr(fa[s]), repr(fb[s])) for s in sorted(ea) if ea[s] == eb[s] and fa[s] < fb[s]]
    print(name, "| ничьи, засчитанные «хуже»: (записей у исп., точно a = b, float a, float b)")
    for e in ex:
        print("   ", e)


sel = {int(k): v for k, v in json.loads(M3.SEL.read_text()).items()}
for N in M3.NS:
    w, c = sel[N]["winner"], sel[N]["best_control"]
    show(f"M12-3 N={N} {w} − {c}", M3.dirs(N, w, (0, 1, 2)), M3.dirs(N, c, (0, 1, 2)))
show("M12-4 linear − none", M4.dirs(M4.B["linear"]), M4.dirs(M4.B["none"]))
