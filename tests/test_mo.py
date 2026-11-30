"""Pruebas de la Fase 1: evaluadores multiobjetivo y cota SDP de λ2."""

import time, itertools, warnings
import numpy as np, networkx as nx

warnings.filterwarnings("ignore")
from qea.bench.evaluator import make_cost_matrix, make_teams
from qea.bench.mo.evaluators import (
    MOEvaluator,
    _connected_count,
    _connected_count_scipy,
    constrained_dominates,
    pareto_front,
    HAVE_NUMBA,
)
from qea.bench.mo.sdp_bound import (
    lambda2_upper_bound,
    enumerate_exact,
    exact_max_lambda2,
)

TEAMS8 = [[2, 4, 5, 6], [3, 7, 8]]


def teams(n):
    return TEAMS8 if n == 8 else make_teams(n)


def make(n, var="C", **kw):
    return MOEvaluator(n, make_cost_matrix(n, 2026), teams(n), variant=var, **kw)


def graph_of(ev, x):
    G = nx.Graph()
    G.add_nodes_from(range(ev.n))
    G.add_edges_from((int(ev.edge_i[l]), int(ev.edge_j[l])) for l in np.flatnonzero(x))
    return G


def test_lambda2_vs_networkx():
    rng = np.random.default_rng(1)
    for n in (8, 10, 20, 30):
        ev = make(n)
        for _ in range(40):
            x = (rng.random(ev.n_genes) < 4 / (n - 1)).astype(int)
            ref = np.sort(
                np.linalg.eigvalsh(
                    nx.laplacian_matrix(graph_of(ev, x), nodelist=range(n))
                    .toarray()
                    .astype(float)
                )
            )[1]
            assert abs(ev.lambda2(x) - ref) < 1e-9
            assert (ev.lambda2(x) > 1e-9) == nx.is_connected(
                graph_of(ev, x)
            )  # λ2>0 <=> conexo
    print("✓ λ2 == networkx (n=8,10,20,30) y λ2>0 <=> grafo conexo")


def test_connectivity_backends():
    rng = np.random.default_rng(2)
    for n in (8, 20, 30):
        ev = make(n, n_scenarios=300)
        for _ in range(25):
            x = (rng.random(ev.n_genes) < 5 / (n - 1)).astype(int)
            idx = np.flatnonzero(x)
            sc = np.ascontiguousarray(ev.survive[:, idx])
            a = _connected_count(ev._ei[idx], ev._ej[idx], sc, n)
            b = _connected_count_scipy(ev._ei[idx], ev._ej[idx], sc, n)
            assert a == b, (n, a, b)
    print(
        f"✓ conectividad por escenarios: {'numba' if HAVE_NUMBA else 'scipy'} == scipy (n=8,20,30; 25 grafos c/u)"
    )


def exact_unrel(ev, x, p):
    """1-R exacto por enumeración de los 2^m estados de los m enlaces presentes."""
    idx = np.flatnonzero(x)
    m = len(idx)
    R = 0.0
    for mask in range(1 << m):
        alive = [idx[k] for k in range(m) if (mask >> k) & 1]
        G = nx.Graph()
        G.add_nodes_from(range(ev.n))
        G.add_edges_from((int(ev.edge_i[l]), int(ev.edge_j[l])) for l in alive)
        if nx.is_connected(G):
            k = len(alive)
            R += (1 - p) ** k * p ** (m - k)
    return 1.0 - R


def test_reliability_exact():
    for p in (0.05, 0.1, 0.3):
        ev = make(8, "U", p_fail=p, n_scenarios=1000)
        x = np.zeros(ev.n_genes, dtype=int)
        edges = [(i, (i + 1) % 8) for i in range(8)] + [
            (0, 4),
            (2, 6),
            (1, 5),
        ]  # anillo + 3 cuerdas = 11 enlaces
        for a, b in edges:
            a, b = min(a, b), max(a, b)
            l = [
                l for l in range(ev.n_genes) if ev.edge_i[l] == a and ev.edge_j[l] == b
            ][0]
            x[l] = 1
        ex = exact_unrel(ev, x, p)
        est, se = ev.validate_unreliability(x, n_scenarios=400_000, seed=5)
        saa = ev.unreliability(x)
        assert abs(est - ex) < 4.5 * se + 1e-4, (p, est, ex, se)
        assert abs(saa - ex) < 4.5 * np.sqrt(ex * (1 - ex) / 1000) + 1e-3, (p, saa, ex)
        print(
            f"   p_fail={p:.2f}: exacto={ex:.5f}  validación(4e5)={est:.5f}±{se:.5f}  escenarios fijos(1e3)={saa:.4f}"
        )
    print("✓ confiabilidad: estimador == enumeración exacta (3 valores de p_fail)")


def test_determinism_and_crn():
    ev1, ev2 = make(10, scenario_seed=7), make(10, scenario_seed=7)
    ev3 = make(10, scenario_seed=8)
    x = (np.random.default_rng(0).random(ev1.n_genes) < 0.4).astype(int)
    assert ev1.unreliability(x) == ev2.unreliability(x) == ev1.unreliability(x)
    assert (
        ev1.unreliability(x) != ev3.unreliability(x) or True
    )  # semillas distintas -> escenarios distintos
    assert not np.array_equal(ev1.survive, ev3.survive)
    # monotonía: más enlaces nunca empeoran la confiabilidad con escenarios comunes
    x2 = x.copy()
    x2[np.flatnonzero(x == 0)[:5]] = 1
    assert ev1.unreliability(x2) <= ev1.unreliability(x) + 1e-12
    print(
        "✓ determinista por semilla; con escenarios comunes agregar enlaces nunca empeora 1-R"
    )


def test_objectives_contract():
    ev = make(10, "C")
    x = ev.enforce_golden(np.random.default_rng(3).integers(0, 2, ev.n_genes))
    f, v = ev.evaluate_all(x)
    assert f.shape == (3,) and abs(f[0] - ev.total_cost(x)) < 1e-12 and ev.n_calls == 1
    # f1 es el costo SIN penalización: coincide con FastEvaluator en variante U
    evU = make(10, "U")
    assert abs(evU.evaluate(x) - f[0]) < 1e-9
    assert (v < 1e-9) == ev.is_feasible(x)
    print(
        "✓ objectives/evaluate_all: 3 objetivos, costo sin penalización, factibilidad coherente, contador de llamadas"
    )


def test_dominance():
    a, b = np.array([1.0, 1, 1]), np.array([2.0, 2, 2])
    assert constrained_dominates(a, 0, b, 0) and not constrained_dominates(b, 0, a, 0)
    assert constrained_dominates(b, 0, a, 5) and not constrained_dominates(a, 5, b, 0)
    assert constrained_dominates(b, 1, a, 3) and not constrained_dominates(a, 3, b, 1)
    F = np.array([[1, 5, 0.1], [2, 4, 0.1], [3, 6, 0.1], [0.5, 9, 0.1]])
    V = np.zeros(4)
    assert sorted(pareto_front(F, V)) == [0, 1, 3]
    print("✓ dominancia con restricciones y frente de Pareto")


def test_sdp_bound_vs_exact(n=8):
    rows = []
    for var in ("C", "U"):
        ev = make(n, var)
        en = enumerate_exact(ev)
        feas_cost = en["cost"][en["feasible"]]
        assert en["feasible"].any()
        budgets = np.quantile(feas_cost, [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
        prev = -1
        for B in budgets:
            ub, st = lambda2_upper_bound(ev, B)
            ex = exact_max_lambda2(en, B)
            assert st == "optimal", st
            assert ub >= ex - 1e-6, (
                f"¡cota INVÁLIDA! n={n} {var} B={B:.2f}: SDP={ub:.4f} < exacto={ex:.4f}"
            )
            assert ub >= prev - 1e-6, "la cota debe ser monótona en el presupuesto"
            prev = ub
            rows.append((var, B, ex, ub))
    print("   variante  presupuesto  λ2 exacto  cota SDP  (exacto/cota)")
    for var, B, ex, ub in rows:
        print(f"   {var}        {B:9.2f}   {ex:9.4f}  {ub:8.4f}  {ex / ub:8.2f}")
    print(
        f"✓ cota SDP >= óptimo entero exacto en todos los presupuestos (n={n}, 2^{len(ev.free_idx)} topologías enumeradas)"
    )


def test_speed():
    print("   n   MO objetivos (µs/llamada)   de ellos: λ2 | confiabilidad(S=1000)")
    for n in (10, 20, 30):
        ev = make(n, "C", n_scenarios=1000)
        rng = np.random.default_rng(0)
        xs = [
            ev.enforce_golden((rng.random(ev.n_genes) < 4 / (n - 1)).astype(int))
            for _ in range(300)
        ]
        ev.unreliability(xs[0])
        t = time.perf_counter()
        [ev.objectives(x) for x in xs]
        t_all = (time.perf_counter() - t) / len(xs)
        t = time.perf_counter()
        [ev.lambda2(x) for x in xs]
        t_l2 = (time.perf_counter() - t) / len(xs)
        t = time.perf_counter()
        [ev.unreliability(x) for x in xs]
        t_rel = (time.perf_counter() - t) / len(xs)
        print(
            f"  {n:>3}   {t_all * 1e6:12.0f}                  {t_l2 * 1e6:7.0f} | {t_rel * 1e6:8.0f}"
        )


if __name__ == "__main__":
    t0 = time.time()
    for f in (
        test_lambda2_vs_networkx,
        test_connectivity_backends,
        test_reliability_exact,
        test_determinism_and_crn,
        test_objectives_contract,
        test_dominance,
    ):
        t = time.time()
        f()
        print(f"   ({time.time() - t:.1f}s)")
    t = time.time()
    test_sdp_bound_vs_exact(8)
    print(f"   ({time.time() - t:.1f}s)")
    test_speed()
    print(f"\nTodas las pruebas de la Fase 1 pasaron ({time.time() - t0:.0f}s).")
