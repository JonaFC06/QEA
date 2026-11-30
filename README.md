# QEA vs GA — Optimización de topologías MAS para arquitecturas de rover

Comparación entre un **Algoritmo Evolutivo Cuántico (QEA)** y un **Algoritmo Genético (GA)** clásico para encontrar la topología de comunicación de menor costo en un sistema multi-agente (MAS), sujeta a restricciones de organización (equipos y jerarquías).

Ambos algoritmos comparten **exactamente la misma función de aptitud** — `Chromosome.get_total_cost()` — a través de un evaluador puente, de modo que la comparación es justa: mismo espacio de búsqueda, mismas restricciones, mismo criterio de costo.

> Beca CeNAT-CONARE | ITCR — CNCA
> Autor: Jonathan D. Fuentes Calvo · Tutor: Dr. Ing. Johan Carvajal Godínez

---

## Contenido del repositorio

| Archivo | Descripción |
|---|---|
| `src/qea/chromosome.py` | Codificación de topologías, restricciones y función de costo. |
| `src/qea/qea_rover_integrado_mejorado.py` | QEA, GA, análisis estadístico y visualización. |
| `src/qea/config.py` | Configuración y validación. |
| `config.toml` | Ejemplo completo de configuración de la CLI. |
| `src/qea/bench/` | Banco de pruebas: evaluador con variantes U/C, cGA, (1+1)-EA, búsqueda aleatoria, MILP, evaluador rápido (ver [Banco de pruebas](#banco-de-pruebas-y-extensión-multiobjetivo-qeabench)). |
| `src/qea/bench/mo/` | Extensión multiobjetivo: costo, λ₂ y confiabilidad; cota SDP; NSGA-II, MOEA/D, MO-QEA; hipervolumen e IGD+. |
| `experiments/` | Scripts de experimentos: `benchmark.py`, `multiobjetivo.py`, `ejemplo_mo.py`. |
| `tests/` | Pruebas (`uv run pytest tests`). |
| `slurm/multiobjetivo.slurm` | Campaña multiobjetivo completa en un nodo (sin probar en Kabré). |
| `docs/` | Resultados de ejemplo de la comparación multiobjetivo y sus figuras. |

---

## Requisitos

- Python 3.13 o superior

```bash
uv sync --locked
```

`uv sync --locked` instala también el grupo `dev` (`pytest`, `pymoo`, `ruff`, `ty`). El banco de pruebas usa además `numba` (conectividad por escenarios), `cvxpy` (cota SDP) y `pandas` (análisis de los experimentos); `pymoo` solo sirve para que las pruebas comparen el hipervolumen contra una implementación independiente.

`qiskit` y `qiskit-aer` solo son necesarios si se usa el modo de observación cuántica real. El script también ofrece un modo clásico (muestreo pseudoaleatorio) que reproduce el colapso del Q-bit sin simulador.

---

## Ejecución desde la CLI (incluido en un cluster)

```bash
git clone https://github.com/johan-carvajal-godinez/QEA.git
cd QEA
uv sync --locked
uv run --no-sync qea -c config.toml
```

La CLI no solicita entrada interactiva. `-c` acepta una ruta TOML; sin ella se usan los valores por defecto de `ExperimentConfig`, iguales a los de `config.toml`. Copia ese archivo para cada experimento y cambia sus claves. La validación rechaza claves desconocidas y valores inválidos antes de iniciar el cálculo.

| Grupo | Claves principales |
|---|---|
| Problema | `n_agents` (mínimo 3), `scenario` (`nominal`, `safe`, `critical`), `max_generations` (mínimo 1), `seed` (entero no negativo), `constraints` |
| QEA | `theta_initial`, `theta_min`, `decay_rate`, `rotation_scheme` (`I`, `II`, `III`), `use_qiskit`, `aer_method` |
| Entrelazamiento (QEA) | `enable_entanglement`, `entanglement_strength` (radianes, >= 0), `entanglement_gate` (`RXX`, `RZZ`, `BOTH`) |
| GA | `pop_size` (mínimo 3), `mutation_rate` y `crossover_rate` (entre 0 y 1) |
| Estadística | `n_replicas` (mínimo 2) |

`config.toml` documenta cada parámetro y sus valores de ejemplo. `constraints` es una lista de equipos, por ejemplo `[[1, 2, 3], [4, 5, 6]]`. El primer nodo de cada equipo es el maestro; los restantes son subordinados. Los nodos empiezan en 1 y cada equipo necesita al menos dos nodos distintos dentro de `1..n_agents`.

Para una prueba rápida, usa una copia del TOML con `use_qiskit = false`, `max_generations = 2` y `n_replicas = 2`. Qiskit puede ser mucho más lento. Las réplicas estadísticas siempre usan el modo clásico y como máximo 50 generaciones.

Para un trabajo por lotes, instala las dependencias antes de enviarlo y ejecuta desde un directorio de resultados. Usa rutas absolutas en el script del planificador:

```bash
cd /ruta/a/resultados/experimento-01
/ruta/a/QEA/.venv/bin/qea -c /ruta/a/QEA/config.toml > run.log 2>&1
```

La ejecución imprime el progreso y el resumen en la salida estándar. Guarda `resultados_integrado.png` en el directorio de trabajo; otra ejecución allí sobrescribe la figura. La matriz de costos de comunicación se genera a partir de `seed`; la CLI todavía no acepta una matriz externa. `scenario` solo etiqueta el experimento.

---

## Uso programático

Si prefieres saltarte el diálogo interactivo e integrar el código en tus propios experimentos:

```python
import numpy as np
from qea import (
    ExperimentConfig,
    ChromosomeEvaluator,
    QEA,
    GeneticAlgorithm,
    plot_comparison,
    run_statistical_analysis,
)

n = 8

# 1. Matriz de costos de comunicación (MCC), simétrica
rng = np.random.default_rng(42)
cost_matrix = np.zeros((n, n))
for i in range(n):
    for j in range(i + 1, n):
        cost_matrix[i, j] = cost_matrix[j, i] = round(rng.uniform(1.0, 6.0), 3)

# 2. Configuración compartida
cfg = ExperimentConfig(
    n_agents=n,
    constraints=[[1, 2, 3], [4, 5, 6]],  # nodo 1 maestro de 2,3 — nodo 4 de 5,6
    max_generations=150,
    rotation_scheme="I",
    use_qiskit=False,  # True para simulación con Qiskit
    seed=42,
)

# 3. Evaluador compartido: única fuente de verdad para ambos algoritmos
ev = ChromosomeEvaluator(cfg.n_agents, cost_matrix, cfg.constraints)

# 4. Ejecutar
qea = QEA(cfg, ev).run(verbose=True)
ga = GeneticAlgorithm(cfg, ev).run(verbose=True)

print(f"QEA: {qea.best_fitness:.4f}   GA: {ga.best_fitness:.4f}")

# 5. Figura y estadística (opcionales)
plot_comparison(qea, ga, cfg, ev, save_path="mi_resultado.png")
stats = run_statistical_analysis(cfg, cost_matrix, n_replicas=30)
```

Ambos algoritmos devuelven un `AlgorithmResult` con: `best_binary`, `best_fitness`, `fitness_history`, `best_history`, `diversity_history`, `time_elapsed` y `label`.

---

## Cómo funciona

### Codificación

Una topología de `n` agentes se representa como un vector binario de `n(n-1)/2` genes — el triángulo superior de la matriz de adyacencia. El gen que conecta los nodos `i < j` (base 1) está en el índice:

```
idx = (2n − i)(i − 1)/2 + (j − i) − 1
```

`1` = enlace de comunicación presente, `0` = ausente.

### Función de aptitud

`Chromosome.get_total_cost()` implementa la Ecuación 1 de Carvajal-Godínez:

```
CI = Σᵢ Σⱼ  c_ij · A_ij(x)
```

Es un problema de **minimización**: menor CI es mejor.

### Genes protegidos (*golden genes*)

Dos fuentes los generan:

- **Por defecto**, los primeros `n−1` genes valen 1 — el nodo 1 se conecta a todos los demás, garantizando conectividad base.
- **Las restricciones** que definas fijan a 1 los enlaces maestro↔subordinado.

`ChromosomeEvaluator` expone estos índices vía `get_protected_indices()` / `get_free_indices()`. El QEA bloquea esos qubits en β=1 (nunca los rota) y el GA los excluye de la mutación, así que ambos exploran el mismo subespacio.

### Esquemas de rotación del QEA

| Esquema | Condición para rotar | Carácter |
|---|---|---|
| **I** | bits difieren (rotación completa si además la solución es peor, θ×0.5 si no) | Expresivo, mejor exploración |
| **II** | bits difieren **y** solución peor | Conservador, converge más lento |
| **III** | bits difieren, sin importar el fitness | Agresivo, riesgo de convergencia prematura |

El ángulo decae exponencialmente (GDAA): `θ(g) = max(θ₀·e^(−λg), θ_min)`.

### Entrelazamiento entre genes de equipo

Con `use_qiskit = true` y `enable_entanglement = true`, el circuito de observación aplica, después de las rotaciones RY y antes de medir, compuertas `RXX` y/o `RZZ` de ángulo `entanglement_strength` entre el enlace líder-primer miembro de cada equipo de `constraints` y los enlaces líder-miembro restantes. Se prefieren a CX porque son simétricas y paramétricas: el líder influye sin determinar. El GA no cambia. En modo clásico, incluidas las réplicas estadísticas, no hay efecto.

---

## Banco de pruebas y extensión multiobjetivo (`qea.bench`)

Además del QEA vs GA de la CLI, el repositorio incluye un banco de pruebas que sigue el protocolo del artículo (presupuesto medido en llamadas al evaluador, variantes **U** = costo lineal y **C** = costo con cotas de grado, 30 instancias pareadas con semillas `2026 + 137r`) y una extensión a **tres objetivos**. Usa `src/qea/chromosome.py` como oráculo de costo y restricciones; no lo modifica.

### Módulos

| Módulo | Contenido |
|---|---|
| `qea.bench.evaluator` | `ChromosomeEvaluator` con variantes U/C (penalización ρ·V), `make_cost_matrix`, `make_teams`, MILP exacto (HiGHS). |
| `qea.bench.fast_evaluator` | `FastEvaluator`: mismo resultado que `Chromosome`, vectorizado (se verifica en `tests/test_fast_evaluator.py`). |
| `qea.bench.algorithms` | QEA (esquemas I/II/III), GA, cGA, (1+1)-EA y búsqueda aleatoria, con `Config` y `Result`. |
| `qea.bench.mo.evaluators` | `MOEvaluator`: objetivos **costo**, **−λ₂** (conectividad algebraica) y **1 − confiabilidad** (fallas independientes de enlaces, escenarios fijos), con la violación de grados como restricción aparte. |
| `qea.bench.mo.sdp_bound` | Cota superior certificada de λ₂ bajo un presupuesto de costo (relajación SDP) y enumeración exacta para n = 8. |
| `qea.bench.mo.algorithms` | NSGA-II, MOEA/D, MO-QEA y búsqueda aleatoria con archivo, bajo el mismo protocolo de presupuesto. |
| `qea.bench.mo.indicators` | Hipervolumen exacto (2D/3D), IGD+, frente no dominado, normalización común. |
| `qea.bench.mo.exact_front` | Frente de Pareto exacto por enumeración (n = 8) para validar a los algoritmos. |

### Cómo correrlo

```bash
uv sync --locked
uv run pytest tests -q                                   # 24 pruebas, ~25 s

uv run python experiments/ejemplo_mo.py                  # ejemplo corto: objetivos y cota SDP
uv run python experiments/benchmark.py --quick           # QEA/GA/cGA/(1+1)-EA/RS vs MILP, ~30 s
uv run python experiments/multiobjetivo.py --quick       # multiobjetivo, ~10 s
uv run python experiments/multiobjetivo.py --tune --workers 4
uv run python experiments/multiobjetivo.py --inst 30 --workers 4     # campaña completa
```

`multiobjetivo.py` es **reanudable**: cada corrida terminada se guarda en `resultados_mo/runs_*.pkl` y, si el proceso muere, basta repetir el mismo comando. Las salidas (`summary_mo.csv`, `statistics_mo.csv`, `raw_mo.csv`, `anytime_mo.png`, `frentes_mo.png`) quedan en `resultados_mo/`. En el clúster: `sbatch slurm/multiobjetivo.slurm` desde la raíz del repositorio (no probado en Kabré; revise partición y tiempo).

### Uso programático

```python
from qea.bench.evaluator import make_cost_matrix, make_teams
from qea.bench.mo.algorithms import run_moead, run_moqea, run_nsga2
from qea.bench.mo.evaluators import MOEvaluator
from qea.bench.mo.indicators import normalized_hv, pooled_reference

n = 10
ev = MOEvaluator(n, make_cost_matrix(n, 2026), make_teams(n), variant="C",
                 p_fail=0.2, n_scenarios=2000, scenario_seed=1)
algos = {"NSGA-II": run_nsga2, "MOEA/D": run_moead, "MO-QEA": run_moqea}
res = {name: fn(ev, budget=10_000, seed=2026) for name, fn in algos.items()}

# Hipervolumen normalizado con ideal/nadir comunes (frente unión de los tres)
ideal, nadir, _ = pooled_reference([r.F for r in res.values()])
for name, r in res.items():
    print(name, len(r.F), normalized_hv(r.F, ideal, nadir))
```

Cada `run_*` devuelve un `MOResult` con el archivo final de soluciones factibles no dominadas (`X`, `F`), "fotos" del archivo a distintos puntos del presupuesto (`snapshots`) y las llamadas hasta la primera solución factible.

### Protocolo de la comparación multiobjetivo

- **Objetivos (a minimizar):** costo lineal, −λ₂ y 1 − confiabilidad; la violación de las cotas de grado se trata como restricción (dominancia con restricciones de Deb, 2002), no como penalización.
- **Presupuesto:** 10⁴ llamadas al evaluador por corrida; ningún algoritmo conoce el presupuesto, así que las "fotos" del archivo a 1 %, 2 %, 5 %, 10 %, 20 %, 50 % y 100 % equivalen a corridas con ese presupuesto.
- **Salida de cada algoritmo:** archivo externo no acotado de soluciones factibles no dominadas, igual para los cuatro.
- **Indicador principal:** hipervolumen normalizado. Por instancia se une el frente de todos los algoritmos; su ideal y nadir normalizan los objetivos; punto de referencia 1.1·(1, 1, 1). Secundarios: IGD+, tamaño del archivo y llamadas hasta la primera solución factible.
- **Confiabilidad:** escenarios de falla fijos por instancia (números aleatorios comunes). El archivo final se vuelve a evaluar con escenarios nuevos (`hv_val`).
- **Estadística:** Wilcoxon pareado con corrección de Holm, Â₁₂ y Friedman, cada algoritmo contra MO-QEA.
- **Tuning:** n = 20, 6 instancias distintas de las de evaluación, 8 configuraciones por algoritmo (`docs/resultados_mo/tuning_mo.json`).
- **Parámetros del MO-QEA en la comparación:** H = 8 (45 cromosomas), θ₀ = 0.05π, λ = 0 (sin decaimiento), θ_min = 0.001π, esquema I, migración local cada 10 generaciones. Fiel al artículo: sin piso de probabilidad.

### Resultados (10 instancias por n, 10⁴ llamadas, variante C, p_fail = 0.2, 2000 escenarios)

Hipervolumen normalizado, media ± desviación entre instancias (`docs/resultados_mo/`):

| n | NSGA-II | MOEA/D | MO-QEA | Búsqueda aleatoria |
|---|---|---|---|---|
| 10 | 0.831 ± 0.096 | 0.832 ± 0.106 | 0.626 ± 0.146 | 0.057 ± 0.107 |
| 20 | 0.796 ± 0.106 | 0.859 ± 0.115 | 0.472 ± 0.162 | 0.000 |
| 30 | 0.732 ± 0.114 | 0.752 ± 0.127 | 0.294 ± 0.104 | 0.000 |

NSGA-II y MOEA/D superan al MO-QEA en los tres tamaños (Wilcoxon pareado con Holm, p = 0.0059, el mínimo alcanzable con 10 instancias; Â₁₂ entre 0.82 y 1.00). Mediana de llamadas hasta la primera solución factible: MO-QEA 679 / 4154 / 8178 (n = 10 / 20 / 30); MOEA/D 156 / 727 / 1862; NSGA-II 270 / 996 / 2202.

![Calidad anytime del archivo](docs/img/mo_anytime.png)
![Frentes finales de la instancia 0](docs/img/mo_frentes.png)

### Validación

- Hipervolumen e IGD+ coinciden con `pymoo`, con Monte Carlo y con fórmulas cerradas.
- La dominancia con restricciones y el ordenamiento no dominado coinciden con una implementación de fuerza bruta.
- La rotación vectorizada del MO-QEA es idéntica a `QuantumChromosome.rotate` (esquemas I, II y III).
- El presupuesto se cumple exactamente, y el archivo de cada algoritmo es el frente factible no dominado de todo lo que evaluó.
- n = 8, variante U: el frente de Pareto exacto (55 puntos, por enumeración de las 2¹⁶ topologías) no es dominado por ningún archivo, y NSGA-II, MOEA/D y MO-QEA alcanzan 0.92–0.95 de su hipervolumen con 1000–5000 llamadas.
- La cota SDP de λ₂ nunca queda por debajo del óptimo entero exacto (n = 8, variantes U y C).

### Límites de estos resultados

- Son 10 instancias por n, no 30.
- El hipervolumen es **relativo**: se normaliza con el frente unión de los cuatro algoritmos de cada instancia. Solo en n = 8 (variante U) existe el frente verdadero.
- Con `p_fail = 0.1` el tercer objetivo es casi degenerado (con grado mínimo 3 la desconexión es ≤ 0.01); por eso el valor por defecto de la comparación es 0.2.
- La confiabilidad usa escenarios fijos (SAA). `hv_val` repite el cálculo con escenarios nuevos y coincide con `hv` dentro de la dispersión.
- El tuning se hizo solo en n = 20.
- Los objetivos se redondean a 10⁻⁹: sin eso, el ruido numérico (~10⁻¹⁵) hacía que topologías con λ₂ idéntico se "dominaran" entre sí.
- Que el MO-QEA tarde en llegar a la factibilidad es un hecho medido; la explicación (el muestreo independiente por gen rara vez cae en la región factible) es una hipótesis que aún no se ha probado.
- En la variante C con n = 8 y dos coordinadores solo 9 de las 2¹⁶ topologías son factibles, por eso el frente exacto se valida con la variante U.

---

## Notas y limitaciones conocidas

- **`use_qiskit=True` es lento.** Construye y mide un circuito de `n(n-1)/2` qubits por generación, con 1 shot cada vez. Para `n > 15` el script recomienda automáticamente el modo clásico; el análisis estadístico siempre lo fuerza a `False`.
- **El entrelazamiento actual no altera los resultados.** `set_constraint_org_team()` marca como protegidos justamente los enlaces líder-miembro que se entrelazan: sus qubits parten fijos en `|1>` y `enforce_golden()` los vuelve a 1 tras medir. Como las compuertas no tocan ningún qubit libre, la distribución de los cromosomas observados es idéntica con o sin entrelazamiento; solo cambia el costo de simular el circuito.
- **`scenario` es solo una etiqueta.** Se imprime y aparece en los títulos de la figura, pero no altera la matriz de costos ni las restricciones.
- **Métodos de coherencia no usados en el flujo principal.** `Chromosome.get_coherence()`, `test_degree_coord()`, `test_degree_funct()` y `get_fitness()` invocan `graph.degree().values()`, sintaxis de NetworkX 1.x que falla en NetworkX 2.0+. No afecta la ejecución porque `get_total_cost()` no depende del grafo, pero esos métodos no son utilizables tal cual con versiones modernas de NetworkX.
- **La MCC se genera aleatoriamente** a partir de la semilla. Para usar costos reales de tu misión, sustituye `cost_matrix` por tu propia matriz simétrica en el uso programático.
- **Reproducibilidad parcial.** `Chromosome.__init__` usa `random.random()` del módulo estándar para inicializar genes no protegidos, fuera del generador sembrado del experimento. Fija `random.seed(...)` si necesitas reproducibilidad estricta bit a bit.
- Matplotlib usa el backend `Agg` (sin ventana interactiva): la figura se guarda a disco, no se muestra en pantalla.

---

## Referencias

- Carvajal-Godínez, J. — modelo de costo de integración para arquitecturas MAS (Ec. 1)
- Xiong et al. (2018) — puertas de rotación cuántica en algoritmos evolutivos
