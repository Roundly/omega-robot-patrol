#!/usr/bin/env bash
#SBATCH --job-name=omega-vn
#SBATCH --partition=a128m512u
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --output=omega-vn-%j.log
# Submit with sbatch scripts/hpc4/submit_hpc4.slurm from the repository root.
# HKUST-GZ HPC4 Kunpeng CPU. Run one Python process pool on this allocation.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from repository root}"
if command -v module >/dev/null 2>&1; then
    module load python/3.13 || echo "Python 3.13 module unavailable. Using existing environment." >&2
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 LP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python=${HPC4_PYTHON:-python3}
if [[ -x .venv/bin/python ]]; then python=.venv/bin/python; fi
mesa_lib=${HPC4_MESA_LIB:-$HOME/voc_icml27/.mesa/lib}
mkdir -p build/hpc4
out=$(mktemp -d "$PWD/build/hpc4/${SLURM_JOB_ID:?}.XXXXXXXX")
echo "Output directory $out"

# Isolate driver/import failures from the deterministic worker processes.
status=0
MUJOCO_GL=osmesa "$python" scripts/hpc4/smoke_mujoco_osmesa.py --out "$out/smoke" \
    >"$out/smoke.log" 2>&1 || status=$?
echo "OSMesa smoke exited $status"
cat "$out/smoke.log"
if [[ $status == 77 && -f "$mesa_lib/libEGL_mesa.so" ]]; then
    echo "Retrying with software EGL from $mesa_lib"
    status=0
    MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless \
        LD_LIBRARY_PATH="$mesa_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        LIBGL_DRIVERS_PATH="$mesa_lib/dri" \
        "$python" scripts/hpc4/smoke_mujoco_osmesa.py --out "$out/smoke_egl" \
        >"$out/smoke_egl.log" 2>&1 || status=$?
    echo "EGL smoke exited $status"
    cat "$out/smoke_egl.log"
fi
echo "$status" > "$out/smoke.exit"
"$python" scripts/hpc4/run_cpu_regression.py --out "$out/cpu" \
    --workers "${SLURM_CPUS_PER_TASK:-1}" --replays "${HPC4_REPLAYS:-100}" \
    --seed "${HPC4_SEED:-4217}"
# Missing optional OpenGL support (77) is a supported CPU-only run.
# A failed accuracy check or unexpected crash must remain visible to Slurm.
if [[ $status != 0 && $status != 77 ]]; then exit "$status"; fi
