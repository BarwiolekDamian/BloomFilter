CXX = g++
MPICXX = mpicxx
NVCC = nvcc

CXXFLAGS = -O3 -march=native -std=c++17 -Wall -Iinclude
# nvcc 12.4 nie dziala z gcc 15 wiec uzywamy g++-13, sm_61 to gtx 1080
NVFLAGS = -O3 -std=c++17 -arch=sm_61 -ccbin g++-13 -Iinclude

all: cpu bin/bloom_cuda

# bez cuda
cpu: bin/datagen bin/bloom_seq bin/bloom_omp bin/bloom_mpi

bin/datagen: src/datagen.cpp include/common.h
	mkdir -p bin
	$(CXX) $(CXXFLAGS) src/datagen.cpp -o bin/datagen

bin/bloom_seq: src/seq.cpp include/common.h
	mkdir -p bin
	$(CXX) $(CXXFLAGS) src/seq.cpp -o bin/bloom_seq

bin/bloom_omp: src/omp.cpp include/common.h
	mkdir -p bin
	$(CXX) $(CXXFLAGS) -fopenmp src/omp.cpp -o bin/bloom_omp

bin/bloom_mpi: src/mpi.cpp include/common.h
	mkdir -p bin
	$(MPICXX) $(CXXFLAGS) src/mpi.cpp -o bin/bloom_mpi

bin/bloom_cuda: src/cuda.cu include/common.h
	mkdir -p bin
	$(NVCC) $(NVFLAGS) src/cuda.cu -o bin/bloom_cuda

clean:
	rm -rf bin tests/tmp
