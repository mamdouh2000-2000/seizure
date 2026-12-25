#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [ -f "venv/bin/activate" ]; then source venv/bin/activate; elif [ -f ".venv/bin/activate" ]; then source .venv/bin/activate; fi
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 seizure_live.py "$@"
