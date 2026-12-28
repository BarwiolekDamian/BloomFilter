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

    // proces 0 wczytuje dane i wysyla reszcie n i q, n = UINT64_MAX oznacza blad
    uint64_t nq[2] = {UINT64_MAX, 0};
    if (rank == 0) {
        if (load_data(p.input, d)) {
            nq[0] = d.n;
            nq[1] = d.q;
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

    // liczniki w funkcjach mpi sa typu int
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

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    MPI_Bcast(filter.data(), words, MPI_UINT32_T, 0, MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    t.dist = MPI_Wtime() - t0;

    // filtr jest juz u wszystkich, zapytania ida partiami:
    // rozdzielenie partii, sprawdzenie, zebranie odpowiedzi w procesie 0
    uint64_t batch = batch_size(p, q);
    std::vector<uint64_t> my_queries(batch / size + 1);
    std::vector<uint8_t> my_mask(batch / size + 1);
    std::vector<int> counts(size), displs(size);
    std::vector<uint8_t> mask;
    if (rank == 0)
        mask.resize(q);

    for (uint64_t off = 0; off < q; off += batch) {
        int cnt = std::min(batch, q - off);
        for (int i = 0; i < size; i++) {
            counts[i] = cnt / size;
            if (i < cnt % size)
                counts[i]++;
            displs[i] = 0;
            if (i > 0)
                displs[i] = displs[i - 1] + counts[i - 1];
        }
        int my_q = counts[rank];
        uint64_t *all_queries = NULL;
        uint8_t *all_mask = NULL;
        if (rank == 0) {
            all_queries = d.queries.data() + off;
            all_mask = mask.data() + off;
        }

        MPI_Barrier(MPI_COMM_WORLD);
        double batch_start = MPI_Wtime();
        MPI_Scatterv(all_queries, counts.data(), displs.data(), MPI_UINT64_T, my_queries.data(), my_q,
                     MPI_UINT64_T, 0, MPI_COMM_WORLD);
        MPI_Barrier(MPI_COMM_WORLD);
        t.in += MPI_Wtime() - batch_start;

        t0 = MPI_Wtime();
        for (int i = 0; i < my_q; i++)
            my_mask[i] = check_key(filter.data(), p.type, p.m, p.k, my_queries[i]);
        double my_time = MPI_Wtime() - t0;
        // czas zapytan = czas najwolniejszego procesu
        double max_time = 0;
        MPI_Reduce(&my_time, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        t.query += max_time;

        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        MPI_Gatherv(my_mask.data(), my_q, MPI_UINT8_T, all_mask, counts.data(), displs.data(), MPI_UINT8_T, 0,
                    MPI_COMM_WORLD);
        MPI_Barrier(MPI_COMM_WORLD);
        t.out += MPI_Wtime() - t0;
        t.batches.push_back(MPI_Wtime() - batch_start);
    }
    t.total = MPI_Wtime() - start;

    int ret = 0;
    if (rank == 0) {
        if (nodes == 1)
            printf("uwaga: wszystko na jednym komputerze (wynik lokalny)\n");
        double after = t.in + t.query + t.out;
        if (after > 0)
            printf("zapytania/s po rozeslaniu filtra (caly wsad): %.3e\n", q / after);
        // kazdy proces trzyma swoja kopie filtra
        uint64_t mem = (uint64_t)size * words * 4;
        ret = print_results("mpi", p, d, t, size, nodes, mem, mask, filter);
    }
    MPI_Bcast(&ret, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return ret;
}
