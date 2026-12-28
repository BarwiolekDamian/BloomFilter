// wersja openmp
#include "common.h"
#include <omp.h>

// wszystkie watki pisza do jednego filtra, wiec bity ustawiamy atomowo
void build_atomic(uint32_t *filter, Params &p, std::vector<uint64_t> &keys)
{
    long long n = keys.size();
#pragma omp parallel for
    for (long long i = 0; i < n; i++) {
        uint64_t h1, h2;
        get_hashes(keys[i], h1, h2);
        for (int j = 0; j < p.k; j++) {
            uint64_t pos = bit_pos(p.type, h1, h2, j, p.m);
            uint32_t bit = 1u << (pos % 32);
#pragma omp atomic
            filter[pos / 32] |= bit;
        }
    }
}

// kazdy watek ma swoja kopie filtra, na koniec laczymy je przez or
void build_local(uint32_t *filter, uint64_t words, Params &p, std::vector<uint64_t> &keys)
{
    int T = omp_get_max_threads();
    std::vector<uint32_t *> copies(T);
    long long n = keys.size();
#pragma omp parallel
    {
        int id = omp_get_thread_num();
        copies[id] = (uint32_t *)calloc(words, 4);

#pragma omp for
        for (long long i = 0; i < n; i++)
            insert_key(copies[id], p.type, p.m, p.k, keys[i]);

#pragma omp for
        for (long long w = 0; w < (long long)words; w++) {
            uint32_t x = 0;
            for (int j = 0; j < T; j++)
                x |= copies[j][w];
            filter[w] = x;
        }
    }
    for (int j = 0; j < T; j++)
        free(copies[j]);
}

int main(int argc, char **argv)
{
    Params p;
    if (!read_args(argc, argv, p))
        return 1;
    // build_local zaklada, ze watkow jest dokladnie tyle ile omp_get_max_threads
    omp_set_dynamic(0);
    if (p.threads > 0)
        omp_set_num_threads(p.threads);
    int T = omp_get_max_threads();

    Times t;
    double start = now();
    Data d;
    if (!load_data(p.input, d))
        return 1;
    t.load = now() - start;
    set_size(p, d.n);

    uint64_t words = p.m / 32;
    std::vector<uint32_t> filter(words, 0);
    double t0 = now();
    if (p.local)
        build_local(filter.data(), words, p, d.keys);
    else
        build_atomic(filter.data(), p, d.keys);
    t.build = now() - t0;

    std::vector<uint8_t> mask(d.q);
    uint64_t batch = batch_size(p, d.q);
    for (uint64_t off = 0; off < d.q; off += batch) {
        long long first = off;
        long long end = std::min(off + batch, d.q);
        t0 = now();
#pragma omp parallel for
        for (long long i = first; i < end; i++)
            mask[i] = check_key(filter.data(), p.type, p.m, p.k, d.queries[i]);
        t.batches.push_back(now() - t0);
        t.query += t.batches.back();
    }
    t.total = now() - start;

    // przy budowie lokalnej kazdy watek mial jeszcze swoja kopie filtra
    uint64_t mem = words * 4;
    if (p.local)
        mem += T * words * 4;
    return print_results("omp", p, d, t, T, 1, mem, mask, filter);
}
