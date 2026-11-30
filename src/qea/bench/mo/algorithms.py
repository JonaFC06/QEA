"""
mo_algorithms.py
================
Algoritmos multiobjetivo para topologías de comunicación, todos sobre el MISMO evaluador
(MOEvaluator de la Fase 1) y con el MISMO protocolo de presupuesto:

    presupuesto = llamadas a ev.evaluate_all(x)   (una llamada = los 3 objetivos + violación)

Algoritmos
----------
  run_nsga2   NSGA-II (Deb et al. 2002) con dominancia con restricciones.
  run_moead   MOEA/D (Zhang & Li 2007), escalarización de Tchebycheff, comparación con
              restricciones (factible > infactible; entre infactibles gana la menor violación).
  run_moqea   MO-QEA: N cromosomas cuánticos (rotación esquema I/II/III del artículo, mismos
              genes protegidos anclados), cada uno ligado a un vector de pesos; el "mejor"
              de cada cromosoma es el mejor para su escalarización; migración local entre
              vecinos cada `mig` generaciones. FIEL al QEA del artículo: sin piso de probabilidad.
  run_mors    Búsqueda aleatoria con archivo (línea base).

Protocolo común (para que la comparación sea justa)
---------------------------------------------------
  * Inicialización: bits uniformes sobre los genes libres, genes protegidos = 1 (como QEA/GA/cGA).
  * Archivo externo NO acotado de soluciones FACTIBLES no dominadas, idéntico para todos los
    algoritmos. La salida de cada algoritmo es ese archivo (no la población final), de modo que
    el indicador no depende de cuántas soluciones retiene cada mecanismo interno.
  * Se guardan "fotos" del archivo en puntos de control de presupuesto -> curvas anytime.
  * El archivo NO se usa para guiar la búsqueda de NSGA-II (usa su población); MOEA/D y MO-QEA
    usan el archivo SOLO para normalizar objetivos (ideal y nadir observados).
"""

import time
from dataclasses import dataclass, field
import numpy as np

TOL = 1e-9
OBJ_DECIMALS = (
    9  # los objetivos se redondean a 1e-9: λ2 y costos acumulan ruido de ~1e-15 y,
)
# sin redondear, dos topologías con λ2 idéntico (p. ej. 5 y 4.999999999999999)
# "se dominarían" por ruido numérico


# ═════════════════════════════════════════════════════════════════════════════
# Seguimiento de presupuesto + archivo + fotos
# ═════════════════════════════════════════════════════════════════════════════
def default_checkpoints(budget):
    pts = {int(budget * f) for f in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)} | {int(budget)}
    return sorted(p for p in pts if p >= 1)


class Tracker:
    """Cuenta llamadas, mantiene el archivo de no dominados factibles y toma fotos."""

    def __init__(self, ev, budget, checkpoints=None):
        self.ev = ev
        self.budget = int(budget)
        self.n = 0
        self.cps = sorted(
            set(checkpoints if checkpoints is not None else default_checkpoints(budget))
            | {self.budget}
        )
        self._ci = 0
        self.AF = np.empty((0, 3))
        self.AX = []
        self.snapshots = {}
        self.first_feasible = None
        self.n_feasible = 0

    @property
    def done(self):
        return self.n >= self.budget

    def eval(self, x):
        f, v = self.ev.evaluate_all(x)
        f = np.round(f, OBJ_DECIMALS)
        self.n += 1
        if v <= TOL:
            self.n_feasible += 1
            if self.first_feasible is None:
                self.first_feasible = self.n
            self._archive_add(x, f)
        while self._ci < len(self.cps) and self.n >= self.cps[self._ci]:
            self.snapshots[self.cps[self._ci]] = self.AF.copy()
            self._ci += 1
        return f, v

    def _archive_add(self, x, f):
        if len(self.AF):
            if np.any(np.all(self.AF <= f, axis=1)):  # dominado o duplicado
                return
            strictly_dominated = np.all(self.AF >= f, axis=1)
            if strictly_dominated.any():
                keep = ~strictly_dominated
                self.AF = self.AF[keep]
                self.AX = [a for a, k in zip(self.AX, keep) if k]
        self.AF = np.vstack([self.AF, f[None, :]])
        self.AX.append(np.asarray(x, dtype=np.int8).copy())

    def bounds(self):
        """(ideal, nadir) observados en el archivo, o None si aún no hay factibles."""
        if not len(self.AF):
            return None
        return self.AF.min(axis=0), self.AF.max(axis=0)


@dataclass
class MOResult:
    label: str
    X: np.ndarray  # (m, n_genes) archivo final
    F: np.ndarray  # (m, 3)
    snapshots: dict  # {n_evals: F}
    n_evals: int
    time_s: float
    first_feasible: object = (
        None  # nº de llamada en que apareció la 1.ª solución factible
    )
    feasible_frac: float = 0.0
    params: dict = field(default_factory=dict)


def _finish(label, tr, t0, params):
    X = (
        np.array(tr.AX, dtype=np.int8)
        if tr.AX
        else np.empty((0, tr.ev.n_genes), np.int8)
    )
    return MOResult(
        label,
        X,
        tr.AF.copy(),
        tr.snapshots,
        tr.n,
        time.time() - t0,
        tr.first_feasible,
        tr.n_feasible / max(tr.n, 1),
        dict(params),
    )


# ═════════════════════════════════════════════════════════════════════════════
# Utilidades comunes
# ═════════════════════════════════════════════════════════════════════════════
def random_population(rng, ev, N):
    X = np.zeros((N, ev.n_genes), dtype=np.int8)
    X[:, ev.free_idx] = rng.integers(0, 2, size=(N, ev.L))
    X[:, ev.protected_idx] = 1
    return X


def make_children(rng, ev, p1, p2, pc, pm):
    """Cruce uniforme (prob. pc) + mutación bit-flip sobre genes libres (prob. pm). 2 hijos."""
    if rng.random() < pc:
        mask = rng.random(ev.n_genes) < 0.5
        c1, c2 = np.where(mask, p1, p2), np.where(mask, p2, p1)
    else:
        c1, c2 = p1.copy(), p2.copy()
    out = []
    for c in (c1, c2):
        c = c.astype(np.int8, copy=True)
        flip = rng.random(ev.L) < pm
        if flip.any():
            idx = ev.free_idx[flip]
            c[idx] = 1 - c[idx]
        out.append(c)
    return out


def das_dennis(H, m=3):
    """Vectores de pesos simplex-lattice: todos (k1..km)/H con suma H. Nº = C(H+m-1, m-1)."""

    def rec(left, k):
        if k == 1:
            yield (left,)
            return
        for i in range(left + 1):
            for rest in rec(left - i, k - 1):
                yield (i,) + rest

    return np.array(list(rec(H, m)), dtype=float) / H


def neighborhoods(W, T):
    """Para cada vector de pesos, los índices de sus T vecinos más cercanos (incluye a sí mismo)."""
    d = np.linalg.norm(W[:, None, :] - W[None, :, :], axis=2)
    return np.argsort(d, axis=1, kind="stable")[:, :T]


def constrained_dominance_matrix(F, V, tol=TOL):
    """D[i, j] = True si i domina a j con restricciones (Deb 2002).
    factible domina a infactible; entre infactibles domina la de menor violación;
    entre factibles, dominancia de Pareto."""
    F, V = np.asarray(F, float), np.asarray(V, float)
    feas = V <= tol
    le = np.all(F[:, None, :] <= F[None, :, :], axis=2)
    lt = np.any(F[:, None, :] < F[None, :, :], axis=2)
    D = (feas[:, None] & feas[None, :]) & le & lt
    D |= feas[:, None] & ~feas[None, :]
    D |= (~feas[:, None] & ~feas[None, :]) & (V[:, None] < V[None, :])
    return D


def nondominated_sort(D):
    """Rangos (0 = mejor frente) a partir de la matriz de dominancia D (orden parcial estricto)."""
    N = len(D)
    cnt = D.sum(axis=0).astype(int)
    rank = np.full(N, -1, dtype=int)
    remaining = np.ones(N, dtype=bool)
    r = 0
    while remaining.any():
        cur = remaining & (cnt == 0)
        if not cur.any():  # no debería ocurrir (D es acíclica)
            cur = remaining.copy()
        rank[cur] = r
        remaining &= ~cur
        cnt = cnt - D[cur].sum(axis=0)
        r += 1
    return rank


def crowding_distance(F):
    """Distancia de agrupamiento NSGA-II dentro de UN frente (F: (m,k))."""
    m, k = F.shape
    d = np.zeros(m)
    if m <= 2:
        d[:] = np.inf
        return d
    for j in range(k):
        o = np.argsort(F[:, j], kind="stable")
        lo, hi = F[o[0], j], F[o[-1], j]
        d[o[0]] = d[o[-1]] = np.inf
        if hi - lo <= 0:
            continue
        d[o[1:-1]] += (F[o[2:], j] - F[o[:-2], j]) / (hi - lo)
    return d


def cdp_better(Fa, Va, Fb, Vb, W, ideal, span, strict):
    """¿a es mejor que b para el vector de pesos W? (Tchebycheff + comparación con restricciones).
    Admite broadcasting. strict=True: estrictamente mejor; False: mejor o igual."""
    fa_ok, fb_ok = (
        np.asarray(Va <= TOL),
        np.asarray(Vb <= TOL),
    )  # np.bool_: '~' no está obsoleto
    ga = np.max(W * (Fa - ideal) / span, axis=-1)
    gb = np.max(W * (Fb - ideal) / span, axis=-1)
    if strict:
        both, inf = ga < gb, Va < Vb
    else:
        both, inf = ga <= gb, Va <= Vb
    return np.where(
        fa_ok & fb_ok,
        both,
        np.where(fa_ok & ~fb_ok, True, np.where(~fa_ok & fb_ok, False, inf)),
    )


class ScaleEstimator:
    """Ideal y rango para normalizar objetivos: del archivo; con un piso basado en la
    dispersión de la población inicial (evita rangos ~0 cuando el archivo aún es chico)."""

    def __init__(self, F0, n_scenarios):
        F0 = np.asarray(F0, float)
        rng_ = F0.max(axis=0) - F0.min(axis=0)
        self.floor = np.maximum(0.1 * rng_, 1.0 / max(n_scenarios, 1))

    def get(self, tr):
        b = tr.bounds()
        if b is None:
            return np.zeros(3), np.ones(3)
        ideal, nadir = b
        return ideal, np.maximum(nadir - ideal, self.floor)


# ═════════════════════════════════════════════════════════════════════════════
# NSGA-II
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class NSGA2Params:
    pop_size: int = 50
    crossover_rate: float = 0.9
    mut_mult: float = 1.0  # pm = mut_mult / |L|


def run_nsga2(ev, budget, seed, params=None, checkpoints=None):
    P = params or NSGA2Params()
    rng = np.random.default_rng(seed + 11000)
    tr = Tracker(ev, budget, checkpoints)
    t0 = time.time()
    pm = P.mut_mult / ev.L
    N = P.pop_size

    X = random_population(rng, ev, N)
    F = np.empty((N, 3))
    V = np.empty(N)
    n_init = 0
    for i in range(N):
        if tr.done:
            break
        F[i], V[i] = tr.eval(X[i])
        n_init += 1
    if n_init < N:
        return _finish("NSGA-II", tr, t0, vars(P))

    def rank_and_crowd(F, V):
        rank = nondominated_sort(constrained_dominance_matrix(F, V))
        crowd = np.zeros(len(F))
        for r in range(rank.max() + 1):
            idx = np.flatnonzero(rank == r)
            crowd[idx] = crowding_distance(F[idx])
        return rank, crowd

    rank, crowd = rank_and_crowd(F, V)
    while not tr.done:
        # --- descendencia por torneo binario (rango, agrupamiento)
        def tournament():
            a, b = rng.integers(0, N, 2)
            if rank[a] != rank[b]:
                return a if rank[a] < rank[b] else b
            if crowd[a] != crowd[b]:
                return a if crowd[a] > crowd[b] else b
            return a if rng.random() < 0.5 else b

        QX, QF, QV = [], [], []
        while len(QX) < N and not tr.done:
            c1, c2 = make_children(
                rng, ev, X[tournament()], X[tournament()], P.crossover_rate, pm
            )
            for c in (c1, c2):
                if len(QX) < N and not tr.done:
                    f, v = tr.eval(c)
                    QX.append(c)
                    QF.append(f)
                    QV.append(v)
        if len(QX) < N:  # presupuesto agotado a mitad de generación
            break
        # --- supervivencia (padres + hijos)
        XX = np.vstack([X, np.array(QX)])
        FF = np.vstack([F, np.array(QF)])
        VV = np.concatenate([V, QV])
        rk = nondominated_sort(constrained_dominance_matrix(FF, VV))
        chosen = []
        for r in range(rk.max() + 1):
            idx = np.flatnonzero(rk == r)
            if len(chosen) + len(idx) <= N:
                chosen.extend(idx.tolist())
            else:
                cd = crowding_distance(FF[idx])
                order = np.argsort(-cd, kind="stable")
                chosen.extend(idx[order[: N - len(chosen)]].tolist())
                break
            if len(chosen) == N:
                break
        chosen = np.array(chosen)
        X, F, V = XX[chosen], FF[chosen], VV[chosen]
        rank, crowd = rank_and_crowd(F, V)

    return _finish("NSGA-II", tr, t0, vars(P))


# ═════════════════════════════════════════════════════════════════════════════
# MOEA/D
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class MOEADParams:
    H: int = 8  # divisiones Das-Dennis -> N = (H+1)(H+2)/2
    T_frac: float = 0.2  # tamaño de vecindad = T_frac · N
    delta: float = 0.9  # prob. de elegir padres en la vecindad
    nr_frac: float = 0.1  # nº máx. de reemplazos = nr_frac · N (mín. 2)
    crossover_rate: float = 0.9
    mut_mult: float = 1.0


def run_moead(ev, budget, seed, params=None, checkpoints=None):
    P = params or MOEADParams()
    rng = np.random.default_rng(seed + 12000)
    tr = Tracker(ev, budget, checkpoints)
    t0 = time.time()
    pm = P.mut_mult / ev.L

    W = np.maximum(das_dennis(P.H, 3), 1e-6)
    N = len(W)
    T = max(3, int(round(P.T_frac * N)))
    B = neighborhoods(W, T)
    nr = max(2, int(round(P.nr_frac * N)))

    X = random_population(rng, ev, N)
    F = np.empty((N, 3))
    V = np.empty(N)
    for i in range(N):
        if tr.done:
            return _finish("MOEA/D", tr, t0, vars(P))
        F[i], V[i] = tr.eval(X[i])
    scale = ScaleEstimator(F, ev.n_scenarios)

    while not tr.done:
        for i in rng.permutation(N):
            if tr.done:
                break
            pool = B[i] if rng.random() < P.delta else np.arange(N)
            a, b = (
                rng.choice(pool, 2, replace=False)
                if len(pool) >= 2
                else (pool[0], pool[0])
            )
            child = make_children(rng, ev, X[a], X[b], P.crossover_rate, pm)[0]
            f, v = tr.eval(child)
            ideal, span = scale.get(tr)
            # reemplazos: sobre las subproblemas del conjunto `pool`, en orden aleatorio
            cand = rng.permutation(pool)
            better = cdp_better(
                f, v, F[cand], V[cand], W[cand], ideal, span, strict=False
            )
            for j in cand[better][:nr]:
                X[j], F[j], V[j] = child, f, v

    return _finish("MOEA/D", tr, t0, vars(P))


# ═════════════════════════════════════════════════════════════════════════════
# MO-QEA
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class MOQEAParams:
    H: int = 8
    T_frac: float = 0.2
    theta0: float = 0.1 * np.pi
    theta_min: float = 0.001 * np.pi
    lam: float = 1e-2  # decaimiento por GENERACIÓN (cada cromosoma hace 1 obs/gen)
    scheme: str = "I"
    mig: int = 10  # migración local cada `mig` generaciones


def rotate_all(alpha, beta, X, B, worse, theta, scheme, locked_mask):
    """Rotación vectorizada, equivalente a QuantumChromosome.rotate (Tabla I) por fila.
    alpha, beta: (N, ng) -> se modifican in situ.  X, B: (N, ng) enteros 0/1.
    worse: (N,) bool = la observación es peor que el mejor del cromosoma.
    theta: escalar o (N,)."""
    diff = (X != B) & ~locked_mask[None, :]
    if not diff.any():
        return
    sgn = np.sign(alpha * beta)
    sgn[sgn == 0] = 1.0
    th = np.broadcast_to(np.asarray(theta, float).reshape(-1, 1), alpha.shape)
    base = np.where(X == 1, -1.0, 1.0)  # (x=1,b=0) -> negativo ; (x=0,b=1) -> positivo
    w = worse[:, None]
    if scheme == "I":
        mag = np.where(w, sgn * th, th / 2.0)
        dtheta = base * mag
    elif scheme == "II":
        dtheta = np.where(w, np.where(B == 1, th, -th), 0.0)
    elif scheme == "III":
        dtheta = np.where(B == 1, th, -th)
    else:
        raise ValueError(scheme)
    dtheta = np.where(diff, dtheta, 0.0)
    c, s = np.cos(dtheta), np.sin(dtheta)
    na, nb = c * alpha - s * beta, s * alpha + c * beta
    norm = np.hypot(na, nb)
    alpha[:] = np.where(diff, na / norm, alpha)
    beta[:] = np.where(diff, nb / norm, beta)


def run_moqea(ev, budget, seed, params=None, checkpoints=None):
    P = params or MOQEAParams()
    rng = np.random.default_rng(seed + 13000)
    tr = Tracker(ev, budget, checkpoints)
    t0 = time.time()

    W = np.maximum(das_dennis(P.H, 3), 1e-6)
    N, ng = len(W), ev.n_genes
    T = max(3, int(round(P.T_frac * N)))
    Bn = neighborhoods(W, T)

    locked = np.zeros(ng, dtype=bool)
    locked[ev.protected_idx] = True
    alpha = np.full((N, ng), 1.0 / np.sqrt(2))
    beta = np.full((N, ng), 1.0 / np.sqrt(2))
    alpha[:, locked] = 0.0
    beta[:, locked] = 1.0

    def observe():
        x = (rng.random((N, ng)) >= alpha**2).astype(np.int8)
        x[:, locked] = 1
        return x

    # generación 0: observación inicial; el "mejor" de cada cromosoma es su 1.ª observación
    Xb = observe()
    Fb = np.empty((N, 3))
    Vb = np.empty(N)
    for i in range(N):
        if tr.done:
            return _finish("MO-QEA", tr, t0, vars(P))
        Fb[i], Vb[i] = tr.eval(Xb[i])
    scale = ScaleEstimator(Fb, ev.n_scenarios)

    g = 0
    while not tr.done:
        g += 1
        theta = max(P.theta0 * np.exp(-P.lam * (g - 1)), P.theta_min)
        X = observe()
        F = np.empty((N, 3))
        V = np.empty(N)
        n_ok = 0
        for i in range(N):
            if tr.done:
                break
            F[i], V[i] = tr.eval(X[i])
            n_ok += 1
        if n_ok < N:
            break
        ideal, span = scale.get(tr)
        # actualizar el mejor de cada cromosoma (estricto, como el QEA del artículo)
        upd = cdp_better(F, V, Fb, Vb, W, ideal, span, strict=True)
        Xb[upd], Fb[upd], Vb[upd] = X[upd], F[upd], V[upd]
        # ¿la observación es peor que el mejor (ya actualizado)?
        worse = cdp_better(Fb, Vb, F, V, W, ideal, span, strict=True)
        rotate_all(alpha, beta, X, Xb, worse, theta, P.scheme, locked)
        # migración local: cada cromosoma adopta el mejor (para SU escalarización) de su vecindad
        if g % P.mig == 0:
            newXb, newFb, newVb = Xb.copy(), Fb.copy(), Vb.copy()
            for i in range(N):
                nb = Bn[i]
                best = i
                for j in nb:
                    if cdp_better(
                        Fb[j], Vb[j], Fb[best], Vb[best], W[i], ideal, span, True
                    ):
                        best = j
                if best != i:
                    newXb[i], newFb[i], newVb[i] = Xb[best], Fb[best], Vb[best]
            Xb, Fb, Vb = newXb, newFb, newVb

    return _finish("MO-QEA", tr, t0, vars(P))


# ═════════════════════════════════════════════════════════════════════════════
# Búsqueda aleatoria con archivo
# ═════════════════════════════════════════════════════════════════════════════
def run_mors(ev, budget, seed, params=None, checkpoints=None):
    rng = np.random.default_rng(seed + 14000)
    tr = Tracker(ev, budget, checkpoints)
    t0 = time.time()
    while not tr.done:
        chunk = min(256, tr.budget - tr.n)
        Xs = random_population(rng, ev, chunk)
        for x in Xs:
            tr.eval(x)
    return _finish("MO-RS", tr, t0, {})


ALGORITHMS = {
    "NSGA-II": (run_nsga2, NSGA2Params),
    "MOEA/D": (run_moead, MOEADParams),
    "MO-QEA": (run_moqea, MOQEAParams),
    "MO-RS": (run_mors, None),
}
