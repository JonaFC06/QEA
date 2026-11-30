"""
fast_evaluator.py
=================
Evaluador vectorizado, equivalente a ChromosomeEvaluator pero 5–50x más rápido
(no construye un Chromosome/networkx en cada llamada).

Chromosome sigue siendo el ORACULO: test_fast_evaluator.py compara ambos evaluadores en
miles de vectores aleatorios. NO modifica chromosome.py ni chromosome_patch.py.
"""

import numpy as np
from qea.bench.evaluator import ChromosomeEvaluator, edge_from_index


class FastEvaluator(ChromosomeEvaluator):
    def __init__(self, n_agents, cost_matrix, constraints=None, variant="U"):
        super().__init__(n_agents, cost_matrix, constraints, variant)
        n, ng = self.n, self.n_genes
        iu = np.array([edge_from_index(n, l) for l in range(ng)]) - 1
        self.edge_i, self.edge_j = iu[:, 0], iu[:, 1]
        self._c = self.cost[self.edge_i, self.edge_j]
        self._B = np.zeros((ng, n))
        self._B[np.arange(ng), self.edge_i] = 1.0
        self._B[np.arange(ng), self.edge_j] = 1.0
        self._ub = np.array(
            [
                self.ub_coord
                if v in self.coordinators
                else (self.ub_funct if v in self.functional else n - 1)
                for v in range(1, n + 1)
            ],
            dtype=float,
        )
        self._isC = variant == "C"

    def _violation(self, x):
        d = x @ self._B
        return float(
            np.maximum(0.0, self.lb - d).sum() + np.maximum(0.0, d - self._ub).sum()
        )

    def evaluate(self, genes):
        x = np.asarray(genes, dtype=float)
        f = float(self._c @ x)
        if self._isC:
            f += self.rho * self._violation(x)
        return f

    def is_feasible(self, genes):
        if not self._isC:
            return True
        return self._violation(np.asarray(genes, dtype=float)) < 1e-9
