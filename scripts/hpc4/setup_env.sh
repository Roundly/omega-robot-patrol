#!/usr/bin/env bash
# Run once on the HPC4 login host, outside the compute job. Set
# HPC4_INSTALL=0 for preinstalled modules or PIP_NO_INDEX/PIP_FIND_LINKS
# for an offline wheelhouse. No root privileges required.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ -z ${HPC4_PYTHON:-} ]] && command -v module >/dev/null 2>&1; then
    module load python/3.13 || echo "Python 3.13 module unavailable. Using python3 on PATH." >&2
fi
python=${HPC4_PYTHON:-python3}
"$python" -c 'import sys; sys.exit("Python 3.9+ required") if sys.version_info < (3,9) else None'

if [[ ${HPC4_INSTALL:-1} == 1 ]]; then
    if "$python" -m venv --system-site-packages .venv; then
        python=.venv/bin/python
        if ! "$python" -m pip install --timeout 10 --retries 1 --only-binary=:all: \
            -r requirements.txt numpy; then
            echo "Optional ARM wheels unavailable. The CPU suite uses the standard library." >&2
        fi
    else
        echo "venv unavailable. Using the selected Python environment." >&2
    fi
fi
"$python" - <<'PY'
import ctypes.util
import importlib.util
import os
import platform
import sys
from pathlib import Path

print(sys.executable, sys.version, platform.machine())
for package in ("mujoco", "numpy", "OpenGL"):
    print(package, "found" if importlib.util.find_spec(package) else "missing")
mesa_lib = Path(os.environ.get("HPC4_MESA_LIB") or Path.home() / "voc_icml27/.mesa/lib")
for name in ("OSMesa", "EGL", "EGL_mesa"):
    local = next((p for p in sorted(mesa_lib.glob(f"lib{name}.so*")) if p.is_file()), None)
    print(name, local or ctypes.util.find_library(name) or "not found on login node")
PY
