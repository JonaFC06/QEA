"""
indicators.py
=============
Indicadores de calidad para frentes de Pareto (minimización, k objetivos; HV exacto para k = 2, 3).

    nondominated_mask(F)            -> máscara de puntos no dominados (duplicados: se conserva el primero)
    hypervolume(F, ref)             -> hipervolumen EXACTO respecto al punto de referencia `ref`
    igd_plus(F, Z)                  -> IGD+ de F respecto al frente de referencia Z (Ishibuchi et al. 2015)
    normalize(F, ideal, nadir)      -> (F - ideal) / (nadir - ideal)
    pooled_reference(list_of_F)     -> (ideal, nadir, frente_unión) para normalizar de forma común

Convenciones:
  * Todos los objetivos se MINIMIZAN.
  * Los puntos que no dominan estrictamente a `ref` (algún f_k >= ref_k) no aportan volumen.
  * Hipervolumen 3D: barrido por rebanadas en el 3.er objetivo; cada rebanada es un HV 2D por
    escalera. Coste O(N² log N): para N ≤ 1000 puntos es de milisegundos.
"""

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
def nondominated_mask(F):
    """True para los puntos no dominados. Entre puntos IDÉNTICOS se conserva solo el primero.

    Barrido por orden lexicográfico: un punto posterior nunca puede dominar a uno anterior
    (salvo que sean iguales), así que basta compararlo con los no dominados ya aceptados.
    Coste O(N · |frente|): maneja 65 536 puntos (enumeración n=8) en ~1 s."""
    F = np.asarray(F, dtype=float)
    n = len(F)
    keep = np.zeros(n, dtype=bool)
    if n == 0:
        return keep
    k = F.shape[1]
    order = np.lexsort(
        tuple(F[:, j] for j in range(k - 1, -1, -1))
    )  # primaria: objetivo 0
    buf = np.empty_like(F)
    m = 0
    for i in order:
        q = F[i]
        if m and np.any(np.all(buf[:m] <= q, axis=1)):
            continue
        buf[m] = q
        m += 1
        keep[i] = True
    return keep


# ─────────────────────────────────────────────────────────────────────────────
def _hv2d(P, ref):
    """HV 2D de puntos P (m,2) respecto a ref (2,). Todos P < ref ya filtrados."""
    if len(P) == 0:
        return 0.0
    o = np.argsort(P[:, 0], kind="stable")
    x = P[o, 0]
    y = np.minimum.accumulate(P[o, 1])
    x_next = np.append(x[1:], ref[0])
    return float(np.sum((x_next - x) * (ref[1] - y)))


def hypervolume(F, ref):
    """Hipervolumen exacto (minimización) de F (N,k) respecto a ref (k,), con k = 1, 2 o 3."""
    F = np.asarray(F, dtype=float)
    ref = np.asarray(ref, dtype=float)
    if F.size == 0:
        return 0.0
    F = F.reshape(-1, len(ref))
    F = F[np.all(F < ref, axis=1)]
    if len(F) == 0:
        return 0.0
    k = F.shape[1]
    if k == 1:
        return float(ref[0] - F[:, 0].min())
    if k == 2:
        return _hv2d(F, ref)
    if k != 3:
        raise NotImplementedError("HV exacto implementado para k <= 3")
    F = F[nondominated_mask(F)]
    o = np.argsort(F[:, 2], kind="stable")
    F = F[o]
    z = np.append(F[:, 2], ref[2])
    total = 0.0
    for i in range(len(F)):
        thick = z[i + 1] - z[i]
        if thick <= 0.0:
            continue
        total += thick * _hv2d(F[: i + 1, :2], ref[:2])
    return float(total)


# ─────────────────────────────────────────────────────────────────────────────
def igd_plus(F, Z):
    """IGD+ : media sobre z∈Z de min_f || max(f - z, 0) ||. Menor es mejor. Si F vacío -> inf."""
    F = np.asarray(F, dtype=float)
    Z = np.asarray(Z, dtype=float)
    if len(F) == 0:
        return float("inf")
    d = np.maximum(F[None, :, :] - Z[:, None, :], 0.0)  # (|Z|, |F|, k)
    return float(np.sqrt((d**2).sum(axis=2)).min(axis=1).mean())


def normalize(F, ideal, nadir):
    F = np.asarray(F, dtype=float)
    span = np.maximum(np.asarray(nadir, float) - np.asarray(ideal, float), 1e-12)
    return (F - np.asarray(ideal, float)) / span


def pooled_reference(fronts):
    """Frente unión (no dominado) de varias matrices F; devuelve (ideal, nadir, frente)."""
    fronts = [np.asarray(f, float).reshape(-1, 3) for f in fronts if len(f)]
    if not fronts:
        return None, None, np.empty((0, 3))
    U = np.vstack(fronts)
    U = U[nondominated_mask(U)]
    return U.min(axis=0), U.max(axis=0), U


REF_POINT_FACTOR = 1.1  # punto de referencia en el espacio normalizado: (1.1, 1.1, 1.1)


def normalized_hv(F, ideal, nadir, factor=REF_POINT_FACTOR):
    """HV de F tras normalizar con (ideal, nadir) comunes; ref = factor·(1,...,1)."""
    if ideal is None or len(F) == 0:
        return 0.0
    Fn = normalize(F, ideal, nadir)
    return hypervolume(Fn, np.full(Fn.shape[1], factor))
