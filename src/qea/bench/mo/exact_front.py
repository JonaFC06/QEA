"""
exact_front.py
==============
Frente de Pareto EXACTO por enumeración para instancias pequeñas (n = 8: 2^16 topologías).

Sirve como "verdad terreno" para validar a los algoritmos multiobjetivo: ningún archivo puede
dominar al frente exacto, y HV/HV_exacto mide qué tan cerca están de lo óptimo.

La enumeración usa los MISMOS escenarios fijos del evaluador (SAA), así que el frente exacto es
el del problema que ven los algoritmos (no el de la confiabilidad "verdadera").
"""

import numpy as np

try:
    from numba import njit

    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False

from qea.bench.mo.sdp_bound import enumerate_exact
from qea.bench.mo.indicators import nondominated_mask

if HAVE_NUMBA:

    @njit(cache=True)
    def _batch_connected(X, survive, ei, ej, n):
        N, ng = X.shape
        S = survive.shape[0]
        out = np.zeros(N, np.int64)
        parent = np.empty(n, np.int64)
        for k in range(N):
            cnt = 0
            for s in range(S):
                for v in range(n):
                    parent[v] = v
                comps = n
                for l in range(ng):
                    if X[k, l] != 0 and survive[s, l]:
                        a = ei[l]
                        while parent[a] != a:
                            parent[a] = parent[parent[a]]
                            a = parent[a]
                        b = ej[l]
                        while parent[b] != b:
                            parent[b] = parent[parent[b]]
                            b = parent[b]
                        if a != b:
                            parent[a] = b
                            comps -= 1
                if comps == 1:
                    cnt += 1
            out[k] = cnt
        return out
else:  # pragma: no cover

    def _batch_connected(X, survive, ei, ej, n):
        out = np.zeros(len(X), np.int64)
        for k in range(len(X)):
            out[k] = round(len(survive) * (1.0 - _unrel_slow(X[k], survive, ei, ej, n)))
        return out

    def _unrel_slow(x, survive, ei, ej, n):
        from qea.bench.mo.evaluators import _connected_count

        idx = np.flatnonzero(x)
        return 1.0 - _connected_count(
            ei[idx], ej[idx], np.ascontiguousarray(survive[:, idx]), n
        ) / len(survive)


def exact_front(ev):
    """Devuelve dict con: F (todas las topologías factibles, 3 objetivos), X, front (no dominados).
    Requiere |L| <= 20."""
    en = enumerate_exact(ev)
    feas = np.flatnonzero(en["feasible"])
    X = en["X"][feas]
    cost = en["cost"][feas]
    lam2 = en["lam2"][feas]
    cnt = _batch_connected(
        np.ascontiguousarray(X), np.ascontiguousarray(ev.survive), ev._ei, ev._ej, ev.n
    )
    unrel = 1.0 - cnt / ev.survive.shape[0]
    F = np.round(np.column_stack([cost, -lam2, unrel]), 9)  # mismo redondeo que Tracker
    nd = nondominated_mask(F)
    return dict(X=X, F=F, front=F[nd], front_X=X[nd])
