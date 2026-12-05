#!/bin/bash
# pomiary
# uzycie: bash scripts/run_experiments.sh          - wszystko
#         bash scripts/run_experiments.sh e1 e3    - tylko wybrane
#
# e1 - fpr dla roznej liczby bitow na klucz
# e3 - openmp, e4 - mpi, e5 - cuda, e8 - wersja sekwencyjna

cd "$(dirname "$0")/.."
make -s all || exit 1

N=${N:-2000000}
Q=${Q:-20000000}
REPS=${REPS:-5}
DATA_DIR=${DATA_DIR:-$HOME/prir_data} # w wsl, bo /mnt/c jest wolne
OUT=results/raw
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

DATA=$DATA_DIR/main_n${N}_q${Q}.bin
if [ ! -f $DATA ]; then
    ./bin/datagen -n $N -q $Q --hit 0.5 -s 1 -o $DATA
fi

STEPS="$*"
if [ -z "$STEPS" ]; then
    STEPS="e1 e8 e3 e4 e5"
fi

for step in $STEPS; do
    echo "== $step"
    if [ $step == e1 ]; then
        # tu liczy sie tylko fpr, wiec wystarczy jedno uruchomienie dla kazdego ziarna
        for seed in 1 2 3 4 5; do
            f=$DATA_DIR/e1_s$seed.bin
            [ -f $f ] || ./bin/datagen -n 1000000 -q 2000000 --hit 0 -s $seed -o $f > /dev/null
            for type in classic blocked; do
                for b in 2 4 6 8 10 12 14 16 20 24; do
                    ./bin/bloom_seq -i $f -t $type -b $b -c $OUT/e1_fpr.csv > /dev/null
                done
            done
        done
    fi
    if [ $step == e8 ]; then
        for type in classic blocked; do
            measure $OUT/e8_seq.csv ./bin/bloom_seq -i $DATA -t $type
        done
    fi
    if [ $step == e3 ]; then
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
        for type in classic blocked; do
            for np in 1 2 3 4 5 6 8 10 12; do
                echo "   $type np=$np"
                measure $OUT/e4_mpi.csv $MPIRUN -np $np ./bin/bloom_mpi -i $DATA -t $type
            done
        done
    fi
    if [ $step == e5 ]; then
        for type in classic blocked; do
            for bs in 32 64 128 256 512 1024; do
                measure $OUT/e5_cuda_block.csv ./bin/bloom_cuda -i $DATA -t $type --block $bs
            done
            for batch in 10000 100000 1000000 10000000 0; do
                measure $OUT/e5_cuda_batch.csv ./bin/bloom_cuda -i $DATA -t $type --batch $batch
            done
        done
    fi
done
echo "koniec, wyniki w $OUT"
