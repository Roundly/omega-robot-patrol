#!/usr/bin/env bash
# From a campus/VPN connection, use an SSH config alias for the HPC4 login host:
#   scripts/hpc4/sync_and_submit.sh username@host
# Optional HPC4_ROOT is relative to the remote home. Each job has its own checkout.
# Use HPC4_PARTITION=a128m512u for the regular CPU queue instead of debug.
set -euo pipefail
cd "$(dirname "$0")/../.."
host=${1:-${HPC4_HOST:-}}
root=${HPC4_ROOT:-omega-vn}
install=${HPC4_INSTALL:-1}
python=${HPC4_PYTHON:-}
mesa_lib=${HPC4_MESA_LIB:-}
partition=${HPC4_PARTITION:-debug}
replays=${HPC4_REPLAYS:-}
if [[ ! $host =~ ^[[:alnum:]_][[:alnum:]_@.-]*$ || ! $root =~ ^[[:alnum:]_][[:alnum:]_./-]*$ ||
      $root == *..* || ! $install =~ ^[01]$ ]]; then
    echo "Supply an SSH hostname, a relative HPC4_ROOT and HPC4_INSTALL=0 or 1." >&2
    exit 2
fi
for path in "$python" "$mesa_lib"; do
    if [[ -n $path && ! $path =~ ^[[:alnum:]_/][[:alnum:]_./-]*$ ]]; then
        echo "Invalid remote path in HPC4_PYTHON or HPC4_MESA_LIB." >&2
        exit 2
    fi
done
if [[ ! $partition =~ ^[[:alnum:]_][[:alnum:]_.-]*$ ]]; then
    echo "Invalid HPC4_PARTITION." >&2
    exit 2
fi
if [[ -n $replays && ! $replays =~ ^[0-9]+$ ]]; then
    echo "HPC4_REPLAYS must be a nonnegative integer." >&2
    exit 2
fi
# Leave unset overrides to the remote environment and setup's module detection.
remote_env="HPC4_INSTALL='$install'"
if [[ -n $python ]]; then remote_env+=" HPC4_PYTHON='$python'"; fi
if [[ -n $mesa_lib ]]; then remote_env+=" HPC4_MESA_LIB='$mesa_lib'"; fi
if [[ -n $replays ]]; then remote_env+=" HPC4_REPLAYS='$replays'"; fi
remote=$root/$(date -u +%Y%m%d-%H%M%S)-$$
ssh "$host" "mkdir -p '$root' && mkdir '$remote'"
rsync -azR --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' \
    src/patrol_vn tests scripts/hpc4 examples/mall examples/river models/omega.xml \
    models/openarm requirements.txt "$host:$remote/"
ssh "$host" "cd '$remote' && export $remote_env &&
    bash scripts/hpc4/setup_env.sh && sbatch --partition='$partition' scripts/hpc4/submit_hpc4.slurm"
printf 'Read the Slurm log in %s:%s and retrieve outputs after completion with\n' "$host" "$remote"
printf 'rsync -az %q %q\n' "$host:$remote/build/hpc4/" "build/hpc4/"
