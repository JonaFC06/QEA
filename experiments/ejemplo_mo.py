import numpy as np
from qea.bench.evaluator import make_cost_matrix, make_teams
from qea.bench.mo.evaluators import MOEvaluator
from qea.bench.mo.sdp_bound import lambda2_upper_bound

n = 10
ev = MOEvaluator(
    n,
    make_cost_matrix(n, 2026),
    make_teams(n),
    variant="C",
    p_fail=0.1,
    n_scenarios=10_000,
    scenario_seed=1,
)

# Una topología aleatoria con los genes protegidos forzados a 1
rng = np.random.default_rng(0)
x = ev.enforce_golden(rng.integers(0, 2, ev.n_genes))

f, v = ev.evaluate_all(x)
print("costo            :", round(f[0], 2))
print("-lambda2         :", round(f[1], 4))
print("1-confiabilidad  :", round(f[2], 4))
print("violación grados :", v, "(0 = factible)")

# Validación con escenarios nuevos (independientes de los 10 000 usados arriba)
est, se = ev.validate_unreliability(x, n_scenarios=200_000)
print(f"1-confiabilidad validada: {est:.4f} ± {se:.4f}")

# Cota superior certificada de lambda2 con ese mismo presupuesto de costo
ub, estado = lambda2_upper_bound(ev, budget=f[0])
print(
    f"lambda2 de esta topología: {-f[1]:.4f}  |  cota superior con su costo: {ub:.4f} ({estado})"
)
