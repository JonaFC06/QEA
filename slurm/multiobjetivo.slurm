#!/bin/bash
# Campaña multiobjetivo completa (tuning + 30 instancias x n=10/20/30) en un nodo.
# SIN PROBAR en Kabré: ajuste partición, tiempo y rutas.
#
# Uso (desde la raíz del repositorio):
#     sbatch slurm/multiobjetivo.slurm
#     OUT=/ruta/a/salidas sbatch slurm/multiobjetivo.slurm
# Es REANUDABLE: si el trabajo muere por tiempo, relance con el mismo OUT y no repite las
# corridas ya terminadas (están en $OUT/resultados_mo/runs_*.pkl).
#SBATCH --job-name=qea-mo
#SBATCH --partition=kura
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --hint=nomultithread
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out

set -eu

REPO=${REPO:-$SLURM_SUBMIT_DIR}
OUT=${OUT:-$REPO/results/mo-$SLURM_JOB_ID}
UV=${UV:-uv}
W=${SLURM_CPUS_PER_TASK:-8}

# Un hilo BLAS por proceso: el paralelismo es por corridas (multiprocessing.Pool).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR="$OUT/.numba_cache"

cd "$REPO"
"$UV" sync --locked
mkdir -p "$OUT"
cd "$OUT"
echo "host $(hostname)  start $(date -Is)  workers $W"

PY="$REPO/.venv/bin/python"
"$PY" -m pytest "$REPO/tests" -q
"$PY" "$REPO/experiments/multiobjetivo.py" --tune --workers "$W" --out "$OUT/resultados_mo"
"$PY" "$REPO/experiments/multiobjetivo.py" --ns 10 20 30 --inst 30 --budget 10000 \
      --workers "$W" --out "$OUT/resultados_mo"
echo "end $(date -Is)"
