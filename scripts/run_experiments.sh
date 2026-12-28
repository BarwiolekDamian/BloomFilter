#!/bin/bash
# pomiary, opis krokow w README
# uzycie: bash scripts/run_experiments.sh          - wszystko
#         bash scripts/run_experiments.sh e1 e3    - tylko wybrane

cd "$(dirname "$0")/.."
make -s all || exit 1
# zeby seq wypisywalo liczby z kropka
export LC_ALL=C

N=${N:-2000000}
Q=${Q:-20000000}
REPS=${REPS:-5}
P_OMP=${P_OMP:-6}
P_MPI=${P_MPI:-6}
BS=${BS:-128}
# dane trzymamy w wsl, bo /mnt/c jest wolne
DATA_DIR=${DATA_DIR:-$HOME/prir_data}
OUT=${OUT:-results/raw}
mkdir -p $DATA_DIR $OUT

export OMP_PLACES=cores
export OMP_PROC_BIND=spread
MPIRUN="mpirun --oversubscribe --bind-to none"

# jedno uruchomienie na rozgrzewke, potem REPS pomiarow zapisywanych do csv
measure() {
    csv=$1
    shift
    "$@" > /dev/null || { echo "blad: $*"; exit 1; }
    for r in $(seq $REPS); do
        "$@" -c $csv > /dev/null || { echo "blad: $*"; exit 1; }
    done
}

all_versions() {
    csv=$1
    shift
    measure $csv ./bin/bloom_seq "$@"
    measure $csv ./bin/bloom_omp -p $P_OMP "$@"
    measure $csv $MPIRUN -np $P_MPI ./bin/bloom_mpi "$@"
    measure $csv ./bin/bloom_cuda --block $BS "$@"
}

# argumenty: plik n q hit ziarno
make_data() {
    [ -f $1 ] || ./bin/datagen -n $2 -q $3 --hit $4 -s $5 -o $1 > /dev/null
}

DATA=$DATA_DIR/main_n${N}_q${Q}.bin
make_data $DATA $N $Q 0.5 1

STEPS="$*"
if [ -z "$STEPS" ]; then
    STEPS="e1 e2 e3 e4 e5 e6 e7 e8 e9 e10"
fi

for step in $STEPS; do
    echo "== $step"
    if [ $step == e1 ]; then
        rm -f $OUT/e1_fpr.csv
        # liczy sie tylko fpr, wiec bez powtorzen, ale dla 5 ziaren
        for seed in 1 2 3 4 5; do
            f=$DATA_DIR/e1_s$seed.bin
            make_data $f 1000000 2000000 0 $seed
            for type in classic blocked; do
                for b in 2 4 6 8 10 12 14 16 20 24; do
                    ./bin/bloom_seq -i $f -t $type -b $b -c $OUT/e1_fpr.csv > /dev/null
                done
            done
        done
    fi
    if [ $step == e2 ]; then
        rm -f $OUT/e2_calib.csv $OUT/e2_test.csv
        # rozmiar filtra dobieramy na osobnych danych (inne ziarno, same klucze spoza zbioru)
        CAL=$DATA_DIR/e2_calib_n${N}_q${Q}.bin
        make_data $CAL $N $Q 0 101
        for type in classic blocked; do
            for b in $(seq 4 0.5 32); do
                ./bin/bloom_seq -i $CAL -t $type -b $b -c $OUT/e2_calib.csv > /dev/null
            done
        done
        # najmniejszy filtr z fpr <= docelowy (kolumny csv: 2 - typ, 7 - m, 27 - fpr),
        # potem pomiar juz na danych testowych
        for target in 0.01 0.001 0.0001; do
            for type in classic blocked; do
                m=$(awk -F, -v t=$type -v f=$target 'NR > 1 && $2 == t && $27 <= f { print $7; exit }' $OUT/e2_calib.csv)
                if [ -z "$m" ]; then
                    echo "   $type: brak filtra dla fpr $target"
                    continue
                fi
                echo "   fpr $target $type: m=$m"
                all_versions $OUT/e2_test.csv -i $DATA -t $type -m $m
            done
        done
    fi
    if [ $step == e3 ]; then
        rm -f $OUT/e3_omp.csv
        for type in classic blocked; do
            for build in atomic local; do
                for p in 1 2 3 4 5 6 8 10 12; do
                    echo "   $type $build p=$p"
                    measure $OUT/e3_omp.csv ./bin/bloom_omp -i $DATA -t $type --build $build -p $p
                done
            done
        done
    fi
    if [ $step == e4 ]; then
        rm -f $OUT/e4_mpi.csv
        for type in classic blocked; do
            for np in 1 2 3 4 5 6 8 10 12; do
                echo "   $type np=$np"
                measure $OUT/e4_mpi.csv $MPIRUN -np $np ./bin/bloom_mpi -i $DATA -t $type
            done
        done
    fi
    if [ $step == e5 ]; then
        rm -f $OUT/e5_cuda_block.csv $OUT/e5_cuda_batch.csv
        for type in classic blocked; do
            for bs in 32 64 128 256 512 1024; do
                measure $OUT/e5_cuda_block.csv ./bin/bloom_cuda -i $DATA -t $type --block $bs
            done
            for batch in 10000 100000 1000000 10000000 0; do
                measure $OUT/e5_cuda_batch.csv ./bin/bloom_cuda -i $DATA -t $type --block $BS --batch $batch
            done
        done
    fi
    if [ $step == e6 ]; then
        rm -f $OUT/e6_hit.csv
        for hit in 0 0.1 0.5 0.9 1; do
            f=$DATA_DIR/hit${hit}_n${N}_q${Q}.bin
            make_data $f $N $Q $hit 1
            for type in classic blocked; do
                echo "   hit=$hit $type"
                all_versions $OUT/e6_hit.csv -i $f -t $type
            done
        done
    fi
    if [ $step == e7 ]; then
        rm -f $OUT/e7_batch.csv
        for type in classic blocked; do
            for batch in 1000 10000 100000 1000000 10000000 0; do
                echo "   $type batch=$batch"
                all_versions $OUT/e7_batch.csv -i $DATA -t $type --batch $batch
            done
        done
    fi
    if [ $step == e8 ]; then
        rm -f $OUT/e8_seq.csv
        for type in classic blocked; do
            measure $OUT/e8_seq.csv ./bin/bloom_seq -i $DATA -t $type
        done
    fi
    if [ $step == e9 ]; then
        rm -f $OUT/e9_two.csv
        for hit in 0.1 0.5 0.9; do
            f=$DATA_DIR/hit${hit}_n${N}_q${Q}.bin
            make_data $f $N $Q $hit 1
            for type in classic blocked; do
                echo "   hit=$hit $type"
                measure $OUT/e9_two.csv ./bin/bloom_seq -i $f -t $type --exact
            done
        done
    fi
    if [ $step == e10 ]; then
        rm -f $OUT/e10_fill.csv $OUT/e10_size.csv $OUT/e10_gpu_q.csv
        for type in classic blocked; do
            for b in 4 8 12 16 20 24; do
                echo "   $type b=$b"
                all_versions $OUT/e10_fill.csv -i $DATA -t $type -b $b
            done
        done
        # filtr 0.25 MB (miesci sie w L2 gpu), 2.5 MB i 25 MB (wiecej niz L3 cpu)
        for n in 200000 2000000 20000000; do
            f=$DATA_DIR/size_n${n}_q${Q}.bin
            make_data $f $n $Q 0.5 1
            for type in classic blocked; do
                echo "   $type n=$n"
                all_versions $OUT/e10_size.csv -i $f -t $type
            done
        done
        for q in 1000000 4000000 20000000; do
            f=$DATA_DIR/gpuq_n${N}_q${q}.bin
            make_data $f $N $q 0.5 1
            for type in classic blocked; do
                measure $OUT/e10_gpu_q.csv ./bin/bloom_cuda --block $BS -i $f -t $type
            done
        done
    fi
done
echo "koniec, wyniki w $OUT"
