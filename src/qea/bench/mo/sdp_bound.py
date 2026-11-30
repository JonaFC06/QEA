"""
sdp_bound.py
============
Cota superior CERTIFICADA para la conectividad algebraica λ2 bajo un presupuesto de costo.

Problema entero (el real):
    max  λ2( L(x) )   s.t.  c.x <= B,  lb <= deg_v(x) <= ub_v,  x_golden = 1,  x binario

λ2 es CÓNCAVA en los pesos de los enlaces (λ2(w) = min_{||u||=1, u ⟂ 1} uᵀ L(w) u es un mínimo de
funciones lineales en w). Relajando x ∈ [0,1] queda un SDP convexo:

    max t   s.t.   L(w) - t (I - 11ᵀ/n) ⪰ 0,   c.w <= B,   0 <= w <= 1,   w_golden = 1,
                   lb <= deg_v(w) <= ub_v

cuyo óptimo es una COTA SUPERIOR del óptimo entero (todo x binario factible es factible en la
relajación). Sirve para dar un gap certificado a las heurísticas, como el MILP lo hace con el costo.

Incluye también el óptimo EXACTO por enumeración para n pequeño (n=8: 2^16 topologías), usado
en test_mo.py para verificar que la cota nunca queda por debajo del óptimo entero.
"""

import numpy as np
import cvxpy as cp


def _structures(ev):
    n, ng = ev.n, ev.n_genes
    free = np.asarray(ev.free_idx, dtype=int)
    gold = np.asarray(ev.protected_idx, dtype=int)
    return n, ng, free, gold


def laplacian_from_weights(ev, w_full):
    n = ev.n
    A = np.zeros((n, n))
    A[ev.edge_i, ev.edge_j] = w_full
    A = A + A.T
    return np.diag(A.sum(axis=1)) - A


def lambda2_upper_bound(ev, budget, solver="SCS", return_w=False, **solver_kw):
    """Cota superior de max λ2 con costo <= budget. Devuelve (cota, estado[, w]).

    Por defecto SCS con eps=1e-7: reporta estado "optimal". Clarabel devuelve el mismo valor
    (4 decimales, n=10/20/30) pero con estado "optimal_inaccurate"; por eso no es el default.
    La cota es numérica: es válida salvo tolerancias del orden de 1e-6.
    """
    if solver == "SCS" and not solver_kw:
        solver_kw = dict(eps=1e-7, max_iters=200000)
    n, ng, free, gold = _structures(ev)
    w = cp.Variable(ng)
    t = cp.Variable()
    # Laplaciano afín en w:  L = Σ_l w_l (e_i - e_j)(e_i - e_j)ᵀ
    Lmat = 0
    for l in range(ng):
        b = np.zeros(n)
        b[ev.edge_i[l]] = 1.0
        b[ev.edge_j[l]] = -1.0
        Lmat = Lmat + w[l] * np.outer(b, b)
    P = np.eye(n) - np.ones((n, n)) / n
    cons = [Lmat - t * P >> 0, w >= 0, w <= 1, ev._c @ w <= budget]
    if len(gold):
        cons.append(w[gold] == 1)
    if ev._isC:
        deg = ev._B.T @ w  # grado de cada nodo
        cons += [deg >= ev.lb, deg <= ev._ub]
    prob = cp.Problem(cp.Maximize(t), cons)
    prob.solve(solver=solver, **solver_kw)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        return (np.nan, prob.status, None) if return_w else (np.nan, prob.status)
    return (
        (float(t.value), prob.status, np.asarray(w.value))
        if return_w
        else (float(t.value), prob.status)
    )


def enumerate_exact(ev, max_free=20):
    """Enumera TODAS las topologías factibles (2^|L|): devuelve costos, λ2 y factibilidad."""
    L = len(ev.free_idx)
    if L > max_free:
        raise ValueError(f"|L|={L} demasiado grande para enumerar")
    N = 1 << L
    free = np.asarray(ev.free_idx, dtype=int)
    X = np.zeros((N, ev.n_genes), dtype=np.int8)
    ids = np.arange(N, dtype=np.int64)
    for k in range(L):
        X[:, free[k]] = (ids >> k) & 1
    if len(ev.protected_idx):
        X[:, ev.protected_idx] = 1
    Xf = X.astype(float)
    cost = Xf @ ev._c
    deg = Xf @ ev._B
    if ev._isC:
        viol = (np.maximum(0, ev.lb - deg) + np.maximum(0, deg - ev._ub)).sum(1)
        feas = viol < 1e-9
    else:
        feas = np.ones(N, dtype=bool)
    # λ2 por lotes
    n = ev.n
    A = np.zeros((N, n, n))
    A[:, ev.edge_i, ev.edge_j] = Xf
    A = A + A.transpose(0, 2, 1)
    Lap = -A
    d = A.sum(2)
    Lap[:, np.arange(n), np.arange(n)] = d
    lam2 = np.linalg.eigvalsh(Lap)[:, 1]
    return dict(X=X, cost=cost, lam2=lam2, feasible=feas)


def exact_max_lambda2(enum, budget):
    """Óptimo entero de max λ2 con costo <= budget (sobre topologías factibles)."""
    ok = enum["feasible"] & (enum["cost"] <= budget + 1e-12)
    if not ok.any():
        return np.nan
    return float(enum["lam2"][ok].max())
