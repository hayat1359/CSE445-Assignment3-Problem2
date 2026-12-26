#!/usr/bin/env bash
# Run this in Ubuntu after installing the packages in the README.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p runs
{
    uname -sr
    head -n 1 /etc/os-release
    python --version
    python -c 'import torch, sklearn; print("PyTorch", torch.__version__, "scikit-learn", sklearn.__version__)'
    ollama --version
    ollama show llama3.2:3b
} > runs/environment.txt
python -m unittest -v test_controller 2>&1 | tee runs/offline_tests.txt
python -u benchmark_runner.py
