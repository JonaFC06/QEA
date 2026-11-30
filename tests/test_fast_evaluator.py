"""Prueba del evaluador rápido: FastEvaluator debe dar EXACTAMENTE lo mismo que Chromosome (el oráculo).
Todas las fases dependen de FastEvaluator, así que esta prueba es la que garantiza que sus resultados
coinciden con los del código de Dr. Carvajal.  Uso:  uv run pytest tests/test_fast_evaluator.py   (~20 s)"""

import numpy as np
from qea.bench.evaluator import ChromosomeEvaluator, make_cost_matrix, make_teams
from qea.bench.fast_evaluator import FastEvaluator

TEAMS8 = [[2, 4, 5, 6], [3, 7, 8]]  # n=8: 2 coordinadores (factible en C)


def teams(n):
    return TEAMS8 if n == 8 else make_teams(n)


def test_fast_vs_oracle():
    rng = np.random.default_rng(1)
    for n in (8, 10, 20, 30):
        for var in ("U", "C"):
            C = make_cost_matrix(n, 2026)
            a = ChromosomeEvaluator(n, C, teams(n), variant=var)
            b = FastEvaluator(n, C, teams(n), variant=var)
            xs = [a.enforce_golden(rng.integers(0, 2, a.n_genes)) for _ in range(1500)]
            fa = np.array([a.evaluate(x) for x in xs])
            fb = np.array([b.evaluate(x) for x in xs])
            assert np.allclose(fa, fb, rtol=0, atol=1e-9), (
                n,
                var,
                np.abs(fa - fb).max(),
            )
            assert [a.is_feasible(x) for x in xs[:300]] == [
                b.is_feasible(x) for x in xs[:300]
            ]
    print("✓ FastEvaluator == Chromosome (n=8,10,20,30; U y C; 1500 vectores c/u)")


def test_n8_counts():
    C = make_cost_matrix(8, 2026)
    ev = FastEvaluator(8, C, TEAMS8, variant="C")
    assert (len(ev.protected_idx), ev.L) == (12, 16)
    assert ev.solve_milp()["feasible"]
    print("✓ n=8 (2 coord.): |P|=12, |L|=16, MILP factible")


if __name__ == "__main__":
    test_fast_vs_oracle()
    test_n8_counts()
    print("\nTodas las pruebas del evaluador rápido pasaron.")
