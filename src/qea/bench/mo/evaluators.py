"""
mo_evaluators.py
================
Evaluador multiobjetivo para topologías de comunicación (Fase 1 de la extensión).

Objetivos (todos a MINIMIZAR):
    f1 = costo lineal          c . x                          (el de siempre, SIN penalización)
    f2 = -lambda_2(L(x))       conectividad algebraica (velocidad de consenso)
    f3 = 1 - R(x)              probabilidad de desconexión con fallas independientes
                               de enlaces (confiabilidad all-terminal)
Restricción:
    V(x) = violación total de las cotas de grado (0 <=> factible)   [la misma de FastEvaluator]

Las restricciones se manejan APARTE (dominancia con restricciones, Deb 2002):
no se suma ρ·V a ningún objetivo, porque una topología densa infeasible tendría
buen λ2 y buena confiabilidad y contaminaría el frente.

Confiabilidad con ESCENARIOS FIJOS (sample average approximation):
    por instancia se sortea una sola vez una matriz S x |genes| de "el enlace sobrevive".
    Así f3 es DETERMINISTA y todos los algoritmos ven exactamente los mismos escenarios
    (números aleatorios comunes). La validación final debe hacerse con otro conjunto,
    mucho más grande (validate_unreliability).

Los genes protegidos (golden) cuentan como enlaces reales y también pueden fallar.

Backend de conectividad: numba (unión-búsqueda) si está instalado; si no, scipy.
Ambos están verificados como equivalentes en test_mo.py.
"""

import numpy as np
from qea.bench.fast_evaluator import FastEvaluator

try:
    from numba import njit

    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False


# ─────────────────────────────────────────────────────────────────────────────
# Conectividad por escenarios
# ─────────────────────────────────────────────────────────────────────────────
if HAVE_NUMBA:

    @njit(cache=True)
    def _connected_count(ei, ej, scen_act, n):
        """ei, ej: extremos de los enlaces ACTIVOS (m). scen_act: (S, m) bool."""
        S, m = scen_act.shape
        parent = np.empty(n, np.int64)
        count = 0
        for s in range(S):
            for v in range(n):
                parent[v] = v
            comps = n
            for k in range(m):
                if scen_act[s, k]:
                    a = ei[k]
                    while parent[a] != a:
                        parent[a] = parent[parent[a]]
                        a = parent[a]
                    b = ej[k]
                    while parent[b] != b:
                        parent[b] = parent[parent[b]]
                        b = parent[b]
                    if a != b:
                        parent[a] = b
                        comps -= 1
            if comps == 1:
                count += 1
        return count
else:  # pragma: no cover

    def _connected_count(ei, ej, scen_act, n):
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        c = 0
        for s in range(scen_act.shape[0]):
            k = scen_act[s]
            g = csr_matrix((np.ones(k.sum()), (ei[k], ej[k])), shape=(n, n))
            c += connected_components(g, directed=False)[0] == 1
        return c


def _connected_count_scipy(ei, ej, scen_act, n):
    """Implementación independiente (referencia) para las pruebas."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    c = 0
    for s in range(scen_act.shape[0]):
        k = scen_act[s]
        g = csr_matrix((np.ones(int(k.sum())), (ei[k], ej[k])), shape=(n, n))
        c += connected_components(g, directed=False)[0] == 1
    return c


# ─────────────────────────────────────────────────────────────────────────────
class MOEvaluator(FastEvaluator):
    """FastEvaluator + λ2 + confiabilidad con escenarios fijos."""

    OBJ_NAMES = ("costo", "-lambda2", "1-confiabilidad")

    def __init__(
        self,
        n_agents,
        cost_matrix,
        constraints=None,
        variant="C",
        p_fail=0.1,
        n_scenarios=1000,
        scenario_seed=0,
    ):
        super().__init__(n_agents, cost_matrix, constraints, variant)
        self.p_fail = float(p_fail)
        self.n_scenarios = int(n_scenarios)
        self.scenario_seed = int(scenario_seed)
        rng = np.random.default_rng(self.scenario_seed)
        # survive[s, l] = el enlace l sobrevive en el escenario s
        self.survive = rng.random((self.n_scenarios, self.n_genes)) >= self.p_fail
        self._ei = self.edge_i.astype(np.int64)
        self._ej = self.edge_j.astype(np.int64)
        self.n_calls = 0  # llamadas a objectives() (contabilidad del presupuesto)

    # -- objetivos individuales ------------------------------------------------
    def total_cost(self, x):
        return float(self._c @ np.asarray(x, dtype=float))

    def violation(self, x):
        return self._violation(np.asarray(x, dtype=float)) if self._isC else 0.0

    def lambda2(self, x):
        x = np.asarray(x, dtype=float)
        n = self.n
        A = np.zeros((n, n))
        A[self._ei, self._ej] = x
        A = A + A.T
        L = np.diag(A.sum(axis=1)) - A
        return float(np.linalg.eigvalsh(L)[1])

    def connected_fraction(self, x, survive=None):
        sv = self.survive if survive is None else survive
        idx = np.flatnonzero(np.asarray(x) > 0)
        if idx.size == 0:
            return 0.0
        scen_act = np.ascontiguousarray(sv[:, idx])
        cnt = _connected_count(self._ei[idx], self._ej[idx], scen_act, self.n)
        return cnt / sv.shape[0]

    def unreliability(self, x):
        return 1.0 - self.connected_fraction(x)

    # -- interfaz para los algoritmos multiobjetivo ---------------------------
    def objectives(self, x):
        """Vector (f1, f2, f3) a minimizar. Cuenta como UNA llamada."""
        self.n_calls += 1
        x = np.asarray(x)
        return np.array([self.total_cost(x), -self.lambda2(x), self.unreliability(x)])

    def evaluate_all(self, x):
        """(objetivos, violación). Cuenta como UNA llamada."""
        return self.objectives(x), self.violation(x)

    # -- validación con escenarios independientes -----------------------------
    def validate_unreliability(
        self, x, n_scenarios=200_000, seed=987654321, chunk=20_000
    ):
        """Estima 1-R con escenarios NUEVOS (no los usados por los algoritmos)."""
        rng = np.random.default_rng(seed)
        idx = np.flatnonzero(np.asarray(x) > 0)
        ei, ej = self._ei[idx], self._ej[idx]
        ok, done = 0, 0
        while done < n_scenarios:
            s = min(chunk, n_scenarios - done)
            sc = rng.random((s, idx.size)) >= self.p_fail
            ok += _connected_count(ei, ej, np.ascontiguousarray(sc), self.n)
            done += s
        p = ok / n_scenarios
        se = float(np.sqrt(max(p * (1 - p), 1e-12) / n_scenarios))
        return 1.0 - p, se


# ─────────────────────────────────────────────────────────────────────────────
# Dominancia con restricciones (Deb et al., 2002) y utilidades
# ─────────────────────────────────────────────────────────────────────────────
def constrained_dominates(fa, va, fb, vb):
    """¿a domina a b? Factible > infeasible; entre infeasibles gana menor violación."""
    if va <= 1e-9 and vb > 1e-9:
        return True
    if va > 1e-9 and vb <= 1e-9:
        return False
    if va > 1e-9 and vb > 1e-9:
        return va < vb
    return bool(np.all(fa <= fb) and np.any(fa < fb))


def pareto_front(F, V=None):
    """Índices de las soluciones no dominadas (con restricciones si se da V)."""
    F = np.asarray(F)
    V = np.zeros(len(F)) if V is None else np.asarray(V)
    keep = []
    for i in range(len(F)):
        if not any(
            constrained_dominates(F[j], V[j], F[i], V[i])
            for j in range(len(F))
            if j != i
        ):
            keep.append(i)
    return np.array(keep, dtype=int)
