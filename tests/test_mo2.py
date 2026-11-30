"""
test_mo2.py  --  Pruebas de la Fase 2 (indicadores + NSGA-II + MOEA/D + MO-QEA + MO-RS)
Uso:  uv run pytest tests/test_mo2.py          (≈ 30-60 s)

Qué se verifica (todo contra una referencia independiente):
  1. Hipervolumen e IGD+ vs fórmulas cerradas, Monte Carlo y pymoo (si está instalado).
  2. Dominancia con restricciones y ordenamiento no dominado vs la fuerza bruta de la Fase 1.
  3. Rotación vectorizada del MO-QEA == QuantumChromosome.rotate del QEA original (3 esquemas).
  4. Presupuesto EXACTO en llamadas al evaluador (incluso cuando no es múltiplo de la población).
  5. Archivo = frente no dominado factible de TODO lo evaluado (comparado con una grabadora).
  6. Determinismo por semilla, fotos del archivo y monotonía del HV.
  7. n=8: frente de Pareto EXACTO por enumeración (2^16): ningún algoritmo puede dominarlo.
"""

import sys, time
import numpy as np

from qea.bench.evaluator import make_cost_matrix, make_teams
from qea.bench.mo.evaluators import MOEvaluator, constrained_dominates, pareto_front
from qea.bench.mo.sdp_bound import enumerate_exact
from qea.bench.algorithms import QuantumChromosome
from qea.bench.mo.indicators import (
    nondominated_mask,
    hypervolume,
    igd_plus,
    normalized_hv,
    pooled_reference,
    normalize,
)
import qea.bench.mo.algorithms as A

TEAMS8 = [[2, 4, 5, 6], [3, 7, 8]]
_t0 = [0.0]


def ok(msg):
    print(f"✓ {msg}\n    ({time.time() - _t0[0]:.1f}s)")
    _t0[0] = time.time()


def instance(n=10, variant="C", p=0.2, S=500, seed=2026):
    teams = TEAMS8 if n == 8 else make_teams(n)
    return MOEvaluator(n, make_cost_matrix(n, seed), teams, variant, p, S, 7)


class Recorder:
    """Envuelve un MOEvaluator y registra TODAS las evaluaciones (x, f, v)."""

    def __init__(self, ev):
        self.ev = ev
        self.log = []

    def __getattr__(self, k):
        return getattr(self.ev, k)

    def evaluate_all(self, x):
        f, v = self.ev.evaluate_all(x)
        self.log.append((np.asarray(x).copy(), f.copy(), v))
        return f, v


# ─────────────────────────────────────────────────────────────────────────────
def test_indicators():
    rng = np.random.default_rng(0)
    ref = np.ones(3)
    assert abs(hypervolume([[0.2, 0.3, 0.4]], ref) - 0.8 * 0.7 * 0.6) < 1e-12
    a, b = np.array([0.2, 0.6, 0.5]), np.array([0.5, 0.2, 0.3])
    ie = np.prod(ref - a) + np.prod(ref - b) - np.prod(ref - np.maximum(a, b))
    assert abs(hypervolume([a, b], ref) - ie) < 1e-12
    F = rng.random((40, 3))
    h0 = hypervolume(F, ref)
    assert (
        abs(hypervolume(np.vstack([F, F[:5], F[:5] + 0.1]), ref) - h0) < 1e-12
    )  # dup/dominados
    assert (
        hypervolume(np.empty((0, 3)), ref) == 0
        and hypervolume([[1, 0.2, 0.2]], ref) == 0
    )
    S = rng.random((300000, 3))
    dom = np.zeros(len(S), bool)
    for f in F:
        dom |= np.all(S >= f, axis=1)
    se = np.sqrt(dom.mean() * (1 - dom.mean()) / len(S))
    assert abs(h0 - dom.mean()) < 4 * se, (h0, dom.mean(), se)
    try:
        from pymoo.indicators.hv import HV
        from pymoo.indicators.igd_plus import IGDPlus

        worst = 0
        for _ in range(100):
            F = rng.random((int(rng.integers(1, 60)), 3)) * 1.2
            worst = max(worst, abs(hypervolume(F, ref) - HV(ref_point=ref)(F)))
        assert worst < 1e-12
        Z, Fp = rng.random((50, 3)), rng.random((30, 3))
        assert abs(igd_plus(Fp, Z) - IGDPlus(Z)(Fp)) < 1e-12
        extra = " + pymoo"
    except ImportError:
        extra = " (pymoo no instalado: se omitió esa comparación)"
    ok(
        "hipervolumen / IGD+ vs fórmula cerrada, inclusión-exclusión, Monte Carlo"
        + extra
    )


def test_dominance_and_sort():
    rng = np.random.default_rng(1)
    for trial in range(30):
        N = int(rng.integers(5, 40))
        F = np.round(rng.random((N, 3)), 1)
        V = np.where(rng.random(N) < 0.4, 0.0, np.round(rng.random(N) * 3))
        D = A.constrained_dominance_matrix(F, V)
        for i in range(N):
            for j in range(N):
                assert D[i, j] == constrained_dominates(F[i], V[i], F[j], V[j]), (i, j)
        rank = A.nondominated_sort(D)
        # rango 0  ==  no dominados (fuerza bruta de la Fase 1)
        assert set(np.flatnonzero(rank == 0)) == set(pareto_front(F, V).tolist())
        # propiedad de rangos: si i domina j entonces rank[i] < rank[j]
        ii, jj = np.nonzero(D)
        assert np.all(rank[ii] < rank[jj])
        # cada elemento de rango r>0 es dominado por alguien de rango r-1
        for j in np.flatnonzero(rank > 0):
            assert np.any(D[rank == rank[j] - 1, j])
    # distancia de agrupamiento: caso conocido (frente 2D lineal)
    Fc = np.array([[0, 1, 0], [0.25, 0.75, 0], [0.5, 0.5, 0], [1, 0, 0.0]])
    cd = A.crowding_distance(Fc)
    assert np.isinf(cd[0]) and np.isinf(cd[3])
    # punto 1: obj1 (0.5-0)/1 + obj2 (1-0.5)/1 = 1.0 ; punto 2: obj1 (1-.25)/1 + obj2 (.75-0)/1 = 1.5
    assert abs(cd[1] - 1.0) < 1e-12 and abs(cd[2] - 1.5) < 1e-12, cd
    ok("dominancia con restricciones, rangos y crowding (30 ensayos vs fuerza bruta)")


def test_weights():
    for H, expect in ((6, 28), (8, 45), (12, 91)):
        W = A.das_dennis(H)
        assert (
            len(W) == expect
            and np.allclose(W.sum(1), 1)
            and len(np.unique(W, axis=0)) == expect
        )
        B = A.neighborhoods(np.maximum(W, 1e-6), 7)
        assert np.all(B[:, 0] == np.arange(len(W)))  # el 1.º vecino es ella misma
    ok("pesos Das-Dennis (conteo, suma 1, sin repetidos) y vecindades")


def test_rotation_equivalence():
    ev = instance(10)
    ng = ev.n_genes
    locked = np.zeros(ng, bool)
    locked[ev.protected_idx] = True
    rng = np.random.default_rng(3)
    for scheme in ("I", "II", "III"):
        N = 12
        ang = rng.random((N, ng)) * np.pi / 2
        ang[:, ::7] = 0.0  # beta=0  (αβ=0 -> sgn = 1)
        ang[:, 3::7] = np.pi / 2  # alpha=0
        alpha, beta = np.cos(ang), np.sin(ang)
        alpha[:, locked] = 0.0
        beta[:, locked] = 1.0
        X = rng.integers(0, 2, (N, ng))
        X[:, locked] = 1
        Bst = rng.integers(0, 2, (N, ng))
        Bst[:, locked] = 1
        worse = rng.random(N) < 0.5
        theta = 0.07 * np.pi
        # referencia: el código original, fila a fila
        ref_a, ref_b = alpha.copy(), beta.copy()
        for i in range(N):
            qc = QuantumChromosome(ng, ev.protected_idx)
            qc.alpha, qc.beta = ref_a[i].copy(), ref_b[i].copy()
            qc.rotate(X[i], Bst[i], bool(worse[i]), theta, scheme)
            ref_a[i], ref_b[i] = qc.alpha, qc.beta
        a2, b2 = alpha.copy(), beta.copy()
        A.rotate_all(a2, b2, X, Bst, worse, theta, scheme, locked)
        assert np.allclose(a2, ref_a, atol=1e-12) and np.allclose(
            b2, ref_b, atol=1e-12
        ), scheme
        assert np.allclose(a2**2 + b2**2, 1.0)
        assert np.all(b2[:, locked] == 1.0) and np.all(
            a2[:, locked] == 0.0
        )  # golden no rotan
    ok(
        "rotación vectorizada == QuantumChromosome.rotate (esquemas I, II, III; golden anclados)"
    )


def test_budget_exact_and_archive():
    for name, (fn, _) in A.ALGORITHMS.items():
        for budget in (1234, 777):  # no múltiplos de la población
            ev = instance(10, "C")
            rec = Recorder(ev)
            c0 = ev.n_calls
            r = fn(rec, budget, 5)
            assert ev.n_calls - c0 == budget == r.n_evals == len(rec.log), (
                name,
                budget,
            )
            # archivo == frente no dominado factible de TODO lo evaluado
            feas = [(x, f) for x, f, v in rec.log if v <= 1e-9]
            if feas:
                Fall = np.round(np.array([f for _, f in feas]), A.OBJ_DECIMALS)
                nd = Fall[nondominated_mask(Fall)]
                assert len(r.F) == len(nd), (name, len(r.F), len(nd))
                key = lambda M: sorted(map(tuple, np.round(M, 12)))
                assert key(r.F) == key(nd), name
            else:
                assert len(r.F) == 0
            # cada miembro: factible, golden=1, y su F coincide con re-evaluarlo
            for x, f in zip(r.X, r.F):
                assert np.all(x[ev.protected_idx] == 1) and ev.violation(x) <= 1e-9
                assert np.allclose(ev.objectives(x), f)
            assert r.F.shape[0] == r.X.shape[0]
            assert not np.any(np.diff(sorted(r.F[:, 0])) < 0)  # sin NaN
    ok(
        "presupuesto exacto + archivo == frente factible no dominado de todo lo evaluado (4 algoritmos × 2 presupuestos)"
    )


def test_determinism_and_snapshots():
    ev = instance(10, "C")
    for name, (fn, _) in A.ALGORITHMS.items():
        r1 = fn(ev, 1500, 9)
        r2 = fn(ev, 1500, 9)
        r3 = fn(ev, 1500, 10)
        assert np.array_equal(r1.F, r2.F) and np.array_equal(r1.X, r2.X), name
        if len(r1.F) and len(r3.F):
            assert r1.F.shape != r3.F.shape or not np.array_equal(r1.F, r3.F), name
        cps = A.default_checkpoints(1500)
        assert sorted(r1.snapshots) == cps and r1.snapshots[1500].shape == r1.F.shape
        # monotonía del HV con referencia FIJA
        ideal = np.array([60.0, -4.0, 0.0])
        nadir = np.array([120.0, 0.0, 0.3])
        hv = [
            normalized_hv(r1.snapshots[c], ideal, nadir)
            if len(r1.snapshots[c])
            else 0.0
            for c in cps
        ]
        assert all(b >= a - 1e-12 for a, b in zip(hv, hv[1:])), (name, hv)
    ok("determinismo por semilla, fotos en los puntos de control y HV monótono")


def test_exact_front_n8():
    # Variante U: las 2^16 topologías son factibles -> frente de Pareto rico y EXACTO.
    # (En la variante C con n=8 solo 9 topologías son factibles: prueba vacía.)
    from qea.bench.mo.exact_front import exact_front

    ev = instance(8, "U", p=0.2, S=500)
    ef = exact_front(ev)
    F, front = ef["F"], ef["front"]
    assert len(F) == 2**16
    # la enumeración por lotes coincide con el evaluador en 300 topologías al azar
    for k in np.random.default_rng(0).choice(len(F), 300, replace=False):
        assert np.allclose(ev.objectives(ef["X"][k]), F[k], atol=2e-9)
    # y el filtro rápido de no dominados coincide con la fuerza bruta en una submuestra
    sub = F[np.random.default_rng(1).choice(len(F), 400, replace=False)]
    bf = [
        not any(
            np.all(sub[j] <= sub[i]) and np.any(sub[j] < sub[i])
            for j in range(len(sub))
        )
        for i in range(len(sub))
    ]
    assert list(nondominated_mask(sub)) == bf
    # factibilidad de la variante C: enumeración == evaluador
    evC = instance(8, "C", p=0.2, S=500)
    enC = enumerate_exact(evC)
    for k in np.random.default_rng(2).choice(2**16, 300, replace=False):
        assert (evC.violation(enC["X"][k]) <= 1e-9) == bool(enC["feasible"][k])
    ideal, nadir = front.min(0), front.max(0)
    hv_exact = normalized_hv(front, ideal, nadir)
    print(f"    n=8 (U): {len(F)} topologías; frente exacto: {len(front)} puntos")
    rows = []
    for name, (fn, _) in A.ALGORITHMS.items():
        for budget in (1000, 5000):
            r = fn(ev, budget, 42)
            if len(r.F):
                # NINGÚN punto del archivo puede dominar (estrictamente) a un punto del frente exacto
                for f in r.F:
                    d = np.all(f <= front, axis=1) & np.any(f < front, axis=1)
                    assert not d.any(), (name, f)
                    # y todo punto factible evaluado está dominado o iguala a alguno del frente exacto
                    assert np.any(np.all(front <= f + 1e-12, axis=1)), (name, f)
            hv = normalized_hv(r.F, ideal, nadir)
            assert hv <= hv_exact + 1e-9
            rows.append(
                (
                    name,
                    budget,
                    len(r.F),
                    hv / hv_exact,
                    igd_plus(
                        normalize(r.F, ideal, nadir), normalize(front, ideal, nadir)
                    )
                    if len(r.F)
                    else float("nan"),
                )
            )
    print("    algoritmo  presupuesto  |archivo|  HV/HV_exacto   IGD+")
    for row in rows:
        print("    %-9s %10d %9d %13.3f %8.4f" % row)
    ok(
        "n=8 (U): frente exacto por enumeración; ningún archivo lo domina; HV ≤ HV exacto"
    )


if __name__ == "__main__":
    _t0[0] = time.time()
    test_indicators()
    test_dominance_and_sort()
    test_weights()
    test_rotation_equivalence()
    test_budget_exact_and_archive()
    test_determinism_and_snapshots()
    test_exact_front_n8()
    print("\nTodas las pruebas de la Fase 2 pasaron.")
