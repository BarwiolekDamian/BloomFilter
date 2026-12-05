#!/bin/bash
# testy poprawnosci
# kazda wersja musi dac taka sama maske i taki sam filtr jak wersja sekwencyjna

cd "$(dirname "$0")/.."
make -s all || exit 1

TMP=tests/tmp
mkdir -p $TMP
errors=0
count=0

run() {
    if ! "$@" > $TMP/log.txt 2>&1; then
        echo "  BLAD przy uruchomieniu: $*"
        cat $TMP/log.txt
        errors=$((errors + 1))
    fi
}

compare() {
    count=$((count + 1))
    if cmp -s $1 $2; then
        echo "  ok   $3"
    else
        echo "  BLAD $3"
        errors=$((errors + 1))
    fi
}

# argumenty: n q hit [opcje filtra]
test_case() {
    n=$1
    q=$2
    hit=$3
    shift 3
    echo "test: n=$n q=$q hit=$hit $*"
    run ./bin/datagen -n $n -q $q --hit $hit -s 7 -o $TMP/data.bin
    for type in classic blocked; do
        opts="-i $TMP/data.bin -t $type $*"
        run ./bin/bloom_seq $opts --exact -o $TMP/mask_ref.bin -f $TMP/filter_ref.bin

        for build in atomic local; do
            run ./bin/bloom_omp $opts -p 4 --build $build -o $TMP/mask.bin -f $TMP/filter.bin
            compare $TMP/mask_ref.bin $TMP/mask.bin "$type omp $build maska"
            compare $TMP/filter_ref.bin $TMP/filter.bin "$type omp $build filtr"
        done

        for np in 1 3; do
            run mpirun --oversubscribe -np $np ./bin/bloom_mpi $opts -o $TMP/mask.bin -f $TMP/filter.bin
            compare $TMP/mask_ref.bin $TMP/mask.bin "$type mpi np=$np maska"
            compare $TMP/filter_ref.bin $TMP/filter.bin "$type mpi np=$np filtr"
        done

        # mala partia zeby sprawdzic dzielenie na kawalki
        run ./bin/bloom_cuda $opts --block 128 --batch 1000 -o $TMP/mask.bin -f $TMP/filter.bin
        compare $TMP/mask_ref.bin $TMP/mask.bin "$type cuda maska"
        compare $TMP/filter_ref.bin $TMP/filter.bin "$type cuda filtr"
    done
}

# przypadki brzegowe
test_case 0 100 0.5
test_case 1 1000 0.5
test_case 1000 0 0.5
test_case 1 2 1.0
test_case 1000 999 0.0
test_case 1000 1001 1.0
test_case 100000 200003 0.3 -k 1
test_case 100000 200003 0.3 -k 16
test_case 100000 200003 0.3 -b 1
test_case 5000 10000 0.5 -m 700
# normalny przypadek
test_case 2000000 3000017 0.5

echo
if [ $errors -eq 0 ]; then
    echo "wszystkie testy ok ($count porownan)"
else
    echo "bledy: $errors"
fi
exit $errors
