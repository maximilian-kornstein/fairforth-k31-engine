#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -c 'import numpy' || { echo 'Install NumPy for python3 first.' >&2; exit 1; }
./pro/prepare.sh >&2
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1
exec python3 pro/quality.py "$@"
