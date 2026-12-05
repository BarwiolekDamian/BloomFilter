// wersja mpi
// proces 0 buduje filtr i wysyla kopie do wszystkich, zapytania sa dzielone miedzy procesy
#include "common.h"
#include <mpi.h>

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    Params p;
    if (!read_args(argc, argv, p, rank == 0)) {
        MPI_Finalize();
        return 1;
    }

    // sprawdzamy na ilu komputerach dzialaja procesy
    char name[MPI_MAX_PROCESSOR_NAME] = {0};
    int len;
    MPI_Get_processor_name(name, &len);
    std::vector<char> names(size * MPI_MAX_PROCESSOR_NAME);
    MPI_Gather(name, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, names.data(), MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0,
               MPI_COMM_WORLD);
    int nodes = 0;
    if (rank == 0) {
        for (int i = 0; i < size; i++) {
            bool same = false;
            for (int j = 0; j < i; j++)
                if (strcmp(&names[i * MPI_MAX_PROCESSOR_NAME], &names[j * MPI_MAX_PROCESSOR_NAME]) == 0)
                    same = true;
            if (!same)
                nodes++;
        }
    }

    Times t;
    Data d;
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    uint64_t nq[2] = {0, 0};
    if (rank == 0) {
        if (load_data(p.input, d)) {
            nq[0] = d.n;
            nq[1] = d.q;
        } else {
            nq[0] = UINT64_MAX; // blad wczytania
        }
        t.load = MPI_Wtime() - start;
    }
    MPI_Bcast(nq, 2, MPI_UINT64_T, 0, MPI_COMM_WORLD);
    if (nq[0] == UINT64_MAX) {
        MPI_Finalize();
        return 1;
    }
    uint64_t n = nq[0], q = nq[1];
    set_size(p, n);

    // liczniki w mpi to int
    if (q > 2000000000ULL || p.m / 32 > 2000000000ULL) {
        if (rank == 0)
            printf("za duze dane dla mpi\n");
        MPI_Finalize();
        return 1;
    }

    int words = p.m / 32;
    std::vector<uint32_t> filter(words, 0);
    if (rank == 0) {
        double t0 = MPI_Wtime();
        for (uint64_t i = 0; i < n; i++)
            insert_key(filter.data(), p.type, p.m, p.k, d.keys[i]);
        t.build = MPI_Wtime() - t0;
    }

    // rozeslanie gotowego filtra
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    MPI_Bcast(filter.data(), words, MPI_UINT32_T, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    t.dist = MPI_Wtime() - t0;

    // podzial zapytan, pierwsze procesy dostaja po jednym wiecej
    std::vector<int> counts(size), displs(size);
    for (int i = 0; i < size; i++) {
        counts[i] = q / size;
        if (i < (int)(q % size))
            counts[i]++;
        displs[i] = 0;
        if (i > 0)
            displs[i] = displs[i - 1] + counts[i - 1];
    }
    int my_q = counts[rank];
    std::vector<uint64_t> my_queries(my_q);
    std::vector<uint8_t> my_mask(my_q);

    t0 = MPI_Wtime();
    MPI_Scatterv(d.queries.data(), counts.data(), displs.data(), MPI_UINT64_T, my_queries.data(), my_q,
                 MPI_UINT64_T, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    t.in = MPI_Wtime() - t0;

    t0 = MPI_Wtime();
    for (int i = 0; i < my_q; i++)
        my_mask[i] = check_key(filter.data(), p.type, p.m, p.k, my_queries[i]);
    double my_time = MPI_Wtime() - t0;
    // czas zapytan = czas najwolniejszego procesu
    MPI_Reduce(&my_time, &t.query, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    std::vector<uint8_t> mask;
    if (rank == 0)
        mask.resize(q);
    MPI_Barrier(MPI_COMM_WORLD);
    t0 = MPI_Wtime();
    MPI_Gatherv(my_mask.data(), my_q, MPI_UINT8_T, mask.data(), counts.data(), displs.data(), MPI_UINT8_T, 0,
                MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    t.out = MPI_Wtime() - t0;
    t.total = MPI_Wtime() - start;

    int ret = 0;
    if (rank == 0) {
        if (nodes == 1)
            printf("uwaga: wszystko na jednym komputerze (wynik lokalny)\n");
        double after = t.in + t.query + t.out;
        if (after > 0)
            printf("zapytania/s po rozeslaniu filtra: %.3e\n", q / after);
        uint64_t mem = (uint64_t)size * words * 4; // kazdy proces ma kopie
        ret = print_results("mpi", p, d, t, size, nodes, mem, mask, filter);
    }
    MPI_Bcast(&ret, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return ret;
}
