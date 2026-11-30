"""
experiment_mo.py  --  Comparación multiobjetivo NSGA-II / MOEA/D / MO-QEA / MO-RS
======================================================================================
Uso (desde la carpeta con todos los .py):

    uv run python experiments/multiobjetivo.py --quick            # humo: ~2 min (n=10, 3 instancias, 2000 llamadas)
    uv run python experiments/multiobjetivo.py --tune             # tuning (n=20, instancias DISJUNTAS de las de evaluación)
    uv run python experiments/multiobjetivo.py                    # comparación principal (usa tuning_mo.json si existe)
    uv run python experiments/multiobjetivo.py --inst 30 --ns 10 20 30 --budget 10000 --workers 8     # campaña completa
    uv run python experiments/multiobjetivo.py --no-run           # solo re-analiza lo ya corrido (runs_*.pkl)

Es REANUDABLE: cada corrida terminada se guarda en resultados_mo/runs_<tipo>.pkl; si el proceso
muere (SLURM, apagón) basta volver a lanzar el mismo comando.

Protocolo
---------
 * Problema: variante C (cotas de grado) por defecto, 3 objetivos a minimizar:
       costo lineal,  -λ2 (conectividad algebraica),  1 - confiabilidad (fallas independientes
       de enlaces con prob. --pfail), más la violación de grados como restricción (Deb 2002).
 * Presupuesto: --budget llamadas al evaluador (cada llamada = 3 objetivos + violación).
   Los algoritmos NO conocen el presupuesto (ningún parámetro depende de él), así que las "fotos"
   del archivo a 1%,2%,5%,10%,20%,50%,100% del presupuesto equivalen a corridas con ese presupuesto.
 * Instancia r: matriz de costos con semilla 2026+137r (como el artículo); escenarios de falla
   fijos por instancia (números aleatorios comunes para los 4 algoritmos).
 * Salida de cada algoritmo: archivo externo NO acotado de factibles no dominados.
 * Indicador principal: hipervolumen NORMALIZADO. Por instancia se forma el frente unión de TODOS los
   algoritmos; ideal y nadir de ese frente normalizan los objetivos; punto de referencia 1.1·(1,1,1).
   Secundarios: IGD+ contra el frente unión, tamaño del archivo, llamadas hasta la 1.ª factible.
 * Validación: el archivo final se re-evalúa con escenarios NUEVOS (--val-scen, independientes de
   los usados en la búsqueda) y se recalcula el HV (columna hv_val): controla el sobreajuste al
   conjunto fijo de escenarios.
 * Estadística (por n y punto de control): Wilcoxon de rangos con signo, pareado por instancia,
   cada algoritmo vs MO-QEA, corrección de Holm; Â12 = P(HV_alg > HV_MO-QEA) (+0.5·empates);
   prueba de Friedman y rangos medios.
"""

import argparse, json, os, pickle, sys, time
from multiprocessing import Pool
import numpy as np

from qea.bench.evaluator import make_cost_matrix, make_teams
from qea.bench.mo.evaluators import MOEvaluator
import qea.bench.mo.algorithms as A
from qea.bench.mo.indicators import (
    nondominated_mask,
    normalized_hv,
    igd_plus,
    normalize,
    pooled_reference,
)

TEAMS8 = [[2, 4, 5, 6], [3, 7, 8]]
ALGOS = ["NSGA-II", "MOEA/D", "MO-QEA", "MO-RS"]
REF_ALGO = "MO-QEA"

# Rejillas de tuning (8 configuraciones por algoritmo, mismo esfuerzo para todos)
GRIDS = {
    "NSGA-II": [
        dict(pop_size=p, mut_mult=m) for p in (10, 20, 50, 100) for m in (1.0, 2.0)
    ],
    "MOEA/D": [dict(H=h, mut_mult=m) for h in (4, 8, 12) for m in (1.0, 2.0)]
    + [dict(H=8, mut_mult=1.0, T_frac=0.1), dict(H=8, mut_mult=1.0, T_frac=0.4)],
    "MO-QEA": [
        dict(H=h, theta0=t * np.pi, lam=l)
        for h in (4, 8)
        for t in (0.05, 0.1)
        for l in (0.0, 1e-2)
    ],
}


# ═════════════════════════════════════════════════════════════════════════════
# Trabajo de una corrida
# ═════════════════════════════════════════════════════════════════════════════
def make_ev(n, variant, pfail, scen, seed):
    teams = TEAMS8 if n == 8 else make_teams(n)
    return MOEvaluator(
        n, make_cost_matrix(n, seed), teams, variant, pfail, scen, seed + 500000
    )


def run_job(job):
    ev = make_ev(job["n"], job["variant"], job["pfail"], job["scen"], job["seed"])
    fn, PC = A.ALGORITHMS[job["algo"]]
    params = PC(**job["params"]) if (PC is not None) else None
    res = fn(ev, job["budget"], job["seed"], params)
    # Revalidación del archivo final con escenarios NUEVOS
    Fv = np.empty_like(res.F)
    for k, x in enumerate(res.X):
        est, _ = ev.validate_unreliability(
            x, job["val_scen"], seed=job["seed"] + 900000
        )
        Fv[k] = [res.F[k, 0], res.F[k, 1], est]
    return dict(
        key=job["key"],
        F=res.F,
        Fval=np.round(Fv, A.OBJ_DECIMALS),
        snapshots=res.snapshots,
        first_feasible=res.first_feasible,
        feas_frac=res.feasible_frac,
        time_s=res.time_s,
        n_archive=len(res.F),
        params=res.params,
    )


def run_all(jobs, path, workers):
    done = {}
    if os.path.exists(path):
        with open(path, "rb") as fh:
            done = pickle.load(fh)
    todo = [j for j in jobs if j["key"] not in done]
    print(
        f"  {len(jobs)} corridas: {len(jobs) - len(todo)} ya hechas, {len(todo)} por hacer",
        flush=True,
    )
    if todo:
        t0, last = time.time(), time.time()
        with Pool(workers) as pool:
            for i, r in enumerate(pool.imap_unordered(run_job, todo), 1):
                done[r["key"]] = r
                if time.time() - last > 30 or i == len(todo):
                    with open(path, "wb") as fh:
                        pickle.dump(done, fh)
                    el = time.time() - t0
                    print(
                        f"  [{i}/{len(todo)}] {el / 60:.1f} min transcurridos, "
                        f"~{el / i * (len(todo) - i) / 60:.1f} min restantes",
                        flush=True,
                    )
                    last = time.time()
    return done


# ═════════════════════════════════════════════════════════════════════════════
# Tuning
# ═════════════════════════════════════════════════════════════════════════════
def tuning(args):
    out = args.out
    jobs = []
    for algo, grid in GRIDS.items():
        for ci, cfg in enumerate(grid):
            for r in range(args.tune_inst):
                seed = 100000 + 137 * r
                jobs.append(
                    dict(
                        key=("tune", algo, ci, r),
                        algo=algo,
                        params=cfg,
                        n=args.tune_n,
                        seed=seed,
                        variant=args.variant,
                        pfail=args.pfail,
                        scen=args.scen,
                        val_scen=10,
                        budget=args.tune_budget,
                    )
                )
    print(
        f"TUNING: n={args.tune_n}, {args.tune_inst} instancias, {args.tune_budget} llamadas, "
        f"{sum(len(g) for g in GRIDS.values())} configuraciones",
        flush=True,
    )
    res = run_all(jobs, os.path.join(out, "runs_tune.pkl"), args.workers)
    # HV por instancia con referencia común a TODAS las configuraciones y algoritmos
    hv = {}
    for r in range(args.tune_inst):
        keys = [k for k in res if k[3] == r]
        ideal, nadir, _ = pooled_reference([res[k]["F"] for k in keys])
        for k in keys:
            hv[k] = normalized_hv(res[k]["F"], ideal, nadir)
    chosen, table = {}, {}
    for algo, grid in GRIDS.items():
        M = np.array(
            [
                [hv[("tune", algo, ci, r)] for r in range(args.tune_inst)]
                for ci in range(len(grid))
            ]
        )
        # rangos de Friedman entre configuraciones (rango 1 = mayor HV), por instancia
        ranks = np.array(
            [(-M[:, r]).argsort().argsort() + 1 for r in range(M.shape[1])]
        ).T
        mean_rank, mean_hv = ranks.mean(axis=1), M.mean(axis=1)
        best = int(np.lexsort((-mean_hv, mean_rank))[0])
        chosen[algo] = grid[best]
        table[algo] = [
            dict(cfg=grid[c], mean_rank=float(mean_rank[c]), mean_hv=float(mean_hv[c]))
            for c in range(len(grid))
        ]
        print(
            f"  {algo}: elegida {grid[best]}  (rango medio {mean_rank[best]:.2f}, HV medio {mean_hv[best]:.3f})"
        )
    with open(os.path.join(out, "tuning_mo.json"), "w") as fh:
        json.dump(
            dict(
                chosen=chosen,
                table=table,
                setup=dict(
                    n=args.tune_n,
                    inst=args.tune_inst,
                    budget=args.tune_budget,
                    variant=args.variant,
                    pfail=args.pfail,
                    scen=args.scen,
                ),
            ),
            fh,
            indent=2,
            default=float,
        )
    return chosen


# ═════════════════════════════════════════════════════════════════════════════
# Comparación principal
# ═════════════════════════════════════════════════════════════════════════════
def main_runs(args, chosen):
    jobs = []
    for n in args.ns:
        for r in range(args.inst):
            seed = 2026 + 137 * r
            for algo in args.algos:
                jobs.append(
                    dict(
                        key=("main", n, r, algo),
                        algo=algo,
                        params=chosen.get(algo, {}),
                        n=n,
                        seed=seed,
                        variant=args.variant,
                        pfail=args.pfail,
                        scen=args.scen,
                        val_scen=args.val_scen,
                        budget=args.budget,
                    )
                )
    # las instancias grandes primero: mejor balance entre procesos
    jobs.sort(key=lambda j: -j["n"])
    print(
        f"COMPARACIÓN: ns={args.ns}, {args.inst} instancias, {args.budget} llamadas, algoritmos {args.algos}",
        flush=True,
    )
    return run_all(jobs, os.path.join(args.out, "runs_main.pkl"), args.workers)


def analyze(res, args):
    import pandas as pd
    from scipy import stats

    out = args.out
    cps = sorted({c for r in res.values() for c in r["snapshots"]})
    rows = []
    for n in args.ns:
        for r in range(args.inst):
            keys = {
                a: ("main", n, r, a) for a in args.algos if ("main", n, r, a) in res
            }
            if len(keys) < len(args.algos):
                continue
            ideal, nadir, U = pooled_reference([res[k]["F"] for k in keys.values()])
            iv, nv, Uv = pooled_reference([res[k]["Fval"] for k in keys.values()])
            for a, k in keys.items():
                d = res[k]
                for c in cps:
                    F = d["snapshots"].get(c, np.empty((0, 3)))
                    row = dict(
                        n=n,
                        inst=r,
                        algo=a,
                        calls=c,
                        hv=normalized_hv(F, ideal, nadir)
                        if ideal is not None
                        else np.nan,
                        size=len(F),
                    )
                    if c == max(cps):
                        row.update(
                            hv_val=normalized_hv(d["Fval"], iv, nv)
                            if iv is not None
                            else np.nan,
                            igd_plus=igd_plus(
                                normalize(d["F"], ideal, nadir),
                                normalize(U, ideal, nadir),
                            )
                            if (ideal is not None and len(d["F"]))
                            else np.inf,
                            first_feasible=d["first_feasible"]
                            if d["first_feasible"] is not None
                            else np.nan,
                            feas_frac=d["feas_frac"],
                            time_s=d["time_s"],
                        )
                    rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "raw_mo.csv"), index=False)
    fin = df[df.calls == max(cps)]

    # ---- resumen
    summ = []
    for (n, a), g in df.groupby(["n", "algo"]):
        s = dict(n=n, algo=a)
        for c in cps:
            h = g[g.calls == c].hv
            s[f"hv_{c}"] = f"{h.mean():.3f} ± {h.std(ddof=1):.3f}"
        gf = g[g.calls == max(cps)]
        s["hv_val_final"] = f"{gf.hv_val.mean():.3f} ± {gf.hv_val.std(ddof=1):.3f}"
        s["igd_plus_median"] = f"{np.median(gf.igd_plus):.4f}"
        s["archivo_mediano"] = int(np.median(gf["size"]))
        s["sin_factible_%"] = f"{100 * (gf['size'] == 0).mean():.0f}"
        ff = gf.first_feasible.dropna()
        s["1a_factible_mediana"] = f"{np.median(ff):.0f}" if len(ff) else "—"
        s["tiempo_medio_s"] = f"{gf.time_s.mean():.1f}"
        summ.append(s)
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(out, "summary_mo.csv"), index=False)

    # ---- estadística pareada
    st = []
    check = sorted(
        {c for c in cps if c in (int(args.budget * 0.1), args.budget)} | {max(cps)}
    )
    for n in args.ns:
        for c in check:
            g = df[(df.n == n) & (df.calls == c)]
            piv = g.pivot(index="inst", columns="algo", values="hv").dropna()
            if len(piv) < 3 or REF_ALGO not in piv:
                continue
            ref = piv[REF_ALGO].values
            comps = []
            for a in args.algos:
                if a == REF_ALGO:
                    continue
                x = piv[a].values
                diff = x - ref
                p = (
                    1.0
                    if np.all(diff == 0)
                    else stats.wilcoxon(x, ref, zero_method="wilcox").pvalue
                )
                p = p if np.isfinite(p) else 1.0
                a12 = float(
                    np.mean(
                        (x[:, None] > ref[None, :]) + 0.5 * (x[:, None] == ref[None, :])
                    )
                )
                comps.append((a, p, a12, float(np.mean(diff))))
            # Holm
            order = np.argsort([c_[1] for c_ in comps])
            m = len(comps)
            holm = {}
            run = 0.0
            for rank, i in enumerate(order):
                run = max(run, min(1.0, (m - rank) * comps[i][1]))
                holm[comps[i][0]] = run
            fr = (
                stats.friedmanchisquare(*[piv[a].values for a in args.algos]).pvalue
                if len(args.algos) >= 3 and len(piv) >= 3
                else np.nan
            )
            ranks = piv[args.algos].rank(axis=1, ascending=False).mean()
            for a, p, a12, md in comps:
                st.append(
                    dict(
                        n=n,
                        calls=c,
                        algo=a,
                        vs=REF_ALGO,
                        n_inst=len(piv),
                        mean_diff_hv=md,
                        p_wilcoxon=p,
                        p_holm=holm[a],
                        A12_algo_mejor_que_ref=a12,
                        friedman_p=fr,
                        rango_medio=ranks[a],
                        rango_medio_ref=ranks[REF_ALGO],
                    )
                )
    pd.DataFrame(st).to_csv(os.path.join(out, "statistics_mo.csv"), index=False)

    plot_anytime(df, args, cps)
    plot_fronts(res, args)
    print("\n=== RESUMEN (HV normalizado, media ± sd entre instancias) ===")
    cols = (
        ["n", "algo"]
        + [f"hv_{c}" for c in cps if c in (int(args.budget * 0.1), args.budget)]
        + [
            "hv_val_final",
            "igd_plus_median",
            "archivo_mediano",
            "sin_factible_%",
            "1a_factible_mediana",
            "tiempo_medio_s",
        ]
    )
    print(summ[cols].to_string(index=False))
    print(
        "\n=== ESTADÍSTICA (cada algoritmo vs MO-QEA; A12>0.5: el algoritmo es mejor que MO-QEA) ==="
    )
    sd = pd.DataFrame(st)
    if len(sd):
        print(
            sd[
                [
                    "n",
                    "calls",
                    "algo",
                    "n_inst",
                    "mean_diff_hv",
                    "p_holm",
                    "A12_algo_mejor_que_ref",
                    "rango_medio",
                    "rango_medio_ref",
                ]
            ].to_string(index=False, float_format=lambda v: f"{v:.4f}")
        )


# ═════════════════════════════════════════════════════════════════════════════
# Gráficos (paleta validada: slots 1-3 del esquema categórico; MO-RS = referencia gris)
# ═════════════════════════════════════════════════════════════════════════════
COLORS = {
    "NSGA-II": "#257de0",
    "MOEA/D": "#f47230",
    "MO-QEA": "#00b894",
    "MO-RS": "#8a8a8a",
}
MARK = {"NSGA-II": "o", "MOEA/D": "s", "MO-QEA": "^", "MO-RS": "x"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def plot_anytime(df, args, cps):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns = list(args.ns)
    fig, axes = plt.subplots(
        1,
        len(ns),
        figsize=(4.6 * len(ns), 3.9),
        sharey=True,
        squeeze=False,
        facecolor="white",
    )
    for ax, n in zip(axes[0], ns):
        _style(ax)
        for a in args.algos:
            g = df[(df.n == n) & (df.algo == a)].groupby("calls").hv
            m, s = g.mean(), g.std(ddof=1).fillna(0)
            x = m.index.values
            lw, ls = (1.6, "--") if a == "MO-RS" else (2.0, "-")
            ax.plot(
                x,
                m.values,
                color=COLORS[a],
                lw=lw,
                ls=ls,
                marker=MARK[a],
                ms=5,
                label=a,
            )
            ax.fill_between(
                x, np.clip(m - s, 0, 1.2), m + s, color=COLORS[a], alpha=0.10, lw=0
            )
        ax.set_xscale("log")
        ax.set_title(f"n = {n}", color=INK, fontsize=11, loc="left")
        ax.set_xlabel("llamadas al evaluador", color=INK2, fontsize=10)
    axes[0][0].set_ylabel("hipervolumen normalizado (↑)", color=INK2, fontsize=10)
    axes[0][0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle(
        f"Calidad anytime del archivo: media ± sd de {args.inst} instancias "
        f"(variante {args.variant}, p_fail = {args.pfail})",
        x=0.01,
        ha="left",
        fontsize=10,
        color=INK,
        wrap=True,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(args.out, "anytime_mo.png"), dpi=170)
    plt.close(fig)


def plot_fronts(res, args):
    """Proyecciones 2D de los archivos finales de la instancia 0 para cada n."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns = list(args.ns)
    pairs = [
        (0, 1, "costo", "−λ₂"),
        (0, 2, "costo", "1 − confiabilidad"),
        (1, 2, "−λ₂", "1 − confiabilidad"),
    ]
    fig, axes = plt.subplots(
        len(ns), 3, figsize=(12.5, 3.5 * len(ns)), squeeze=False, facecolor="white"
    )
    for i, n in enumerate(ns):
        for j, (p, q, xl, yl) in enumerate(pairs):
            ax = axes[i][j]
            _style(ax)
            for a in args.algos:
                k = ("main", n, 0, a)
                if k not in res or not len(res[k]["F"]):
                    continue
                F = res[k]["F"]
                ax.scatter(
                    F[:, p],
                    F[:, q],
                    s=18 if a != "MO-RS" else 26,
                    color=COLORS[a],
                    marker=MARK[a],
                    alpha=0.8,
                    linewidths=1.0 if a == "MO-RS" else 0.4,
                    edgecolors="white" if a != "MO-RS" else COLORS[a],
                    label=a,
                    zorder=3 if a == "MO-QEA" else 2,
                )
            ax.set_xlabel(xl, color=INK2, fontsize=9)
            ax.set_ylabel(yl, color=INK2, fontsize=9)
            if j == 0:
                ax.set_title(
                    f"n = {n}  (instancia 0, archivos finales)",
                    loc="left",
                    fontsize=10,
                    color=INK,
                )
            if i == 0 and j == 2:
                ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "frentes_mo.png"), dpi=150)
    plt.close(fig)


# ═════════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", type=int, nargs="+", default=[10, 20, 30])
    ap.add_argument("--inst", type=int, default=30)
    ap.add_argument("--budget", type=int, default=10000)
    ap.add_argument("--variant", default="C", choices=["U", "C"])
    ap.add_argument("--pfail", type=float, default=0.2)
    ap.add_argument(
        "--scen", type=int, default=2000, help="escenarios fijos usados en la búsqueda"
    )
    ap.add_argument(
        "--val-scen",
        type=int,
        default=20000,
        help="escenarios NUEVOS para validar el archivo final",
    )
    ap.add_argument("--algos", nargs="+", default=ALGOS)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--out", default="resultados_mo")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--tune-n", type=int, default=20)
    ap.add_argument("--tune-inst", type=int, default=6)
    ap.add_argument("--tune-budget", type=int, default=10000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-run", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.ns, args.inst, args.budget, args.val_scen = [10], 3, 2000, 5000
        args.tune_n, args.tune_inst, args.tune_budget = 10, 2, 1500
    os.makedirs(args.out, exist_ok=True)

    chosen = {}
    tpath = os.path.join(args.out, "tuning_mo.json")
    if args.tune:
        chosen = tuning(args)
        return
    if os.path.exists(tpath):
        chosen = json.load(open(tpath))["chosen"]
        print("Usando parámetros de", tpath, "->", chosen)
    else:
        print(
            "No hay tuning_mo.json: se usan los parámetros por defecto de cada algoritmo."
        )
    if args.no_run:
        with open(os.path.join(args.out, "runs_main.pkl"), "rb") as fh:
            res = pickle.load(fh)
    else:
        res = main_runs(args, chosen)
    analyze(res, args)


if __name__ == "__main__":
    main()
