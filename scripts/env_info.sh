#!/bin/bash
# zapisuje konfiguracje komputera do results/env.txt

cd "$(dirname "$0")/.."
mkdir -p results
{
    date
    echo "== system"
    uname -a
    grep PRETTY_NAME /etc/os-release
    echo "== cpu"
    lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|Socket|MHz|L1d|L2|L3"
    echo "== ram"
    free -h | head -2
    echo "== gpu"
    nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv
    echo "== kompilatory"
    g++ --version | head -1
    g++-13 --version | head -1
    nvcc --version | tail -2
    echo "== mpi"
    ompi_info | grep "Open MPI:" | head -1
    echo "== flagi"
    grep -E "^(CXXFLAGS|NVFLAGS)" Makefile
} > results/env.txt 2>&1
cat results/env.txt
