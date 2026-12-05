// wersja cuda
#include "common.h"
#include <cuda_runtime.h>

#define CHECK(x)                                                                    \
    {                                                                               \
        cudaError_t err = (x);                                                      \
        if (err != cudaSuccess) {                                                   \
            printf("blad cuda: %s (linia %d)\n", cudaGetErrorString(err), __LINE__); \
            exit(1);                                                                \
        }                                                                           \
    }

cudaEvent_t ev_start, ev_stop;

void timer_start()
{
    cudaEventRecord(ev_start);
}

// zwraca czas w sekundach od timer_start
double timer_stop()
{
    cudaEventRecord(ev_stop);
    cudaEventSynchronize(ev_stop);
    float ms;
    cudaEventElapsedTime(&ms, ev_start, ev_stop);
    return ms / 1000.0;
}

// jeden watek = jeden klucz
// kilka watkow moze trafic w to samo slowo, dlatego atomicOr
__global__ void build_kernel(uint32_t *filter, int type, uint64_t m, int k, uint64_t *keys, uint64_t n)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    uint64_t h1, h2;
    get_hashes(keys[i], h1, h2);
    for (int j = 0; j < k; j++) {
        uint64_t pos = bit_pos(type, h1, h2, j, m);
        atomicOr(&filter[pos / 32], 1u << (pos % 32));
    }
}

// jeden watek = jedno zapytanie
__global__ void query_kernel(uint32_t *filter, int type, uint64_t m, int k, uint64_t *queries, uint8_t *mask,
                             uint64_t count)
{
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        mask[i] = check_key(filter, type, m, k, queries[i]);
}

int main(int argc, char **argv)
{
    Params p;
    if (!read_args(argc, argv, p))
        return 1;

    CHECK(cudaFree(0)); // inicjalizacja gpu przed pomiarem
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);

    Times t;
    double start = now();
    Data d;
    if (!load_data(p.input, d))
        return 1;
    t.load = now() - start;
    set_size(p, d.n);

    uint64_t words = p.m / 32;
    uint64_t batch = d.q;
    if (p.batch > 0 && p.batch < d.q)
        batch = p.batch;
    int bs = p.block;

    uint32_t *d_filter;
    uint64_t *d_keys, *d_queries;
    uint8_t *d_mask;
    CHECK(cudaMalloc(&d_filter, words * 4));
    CHECK(cudaMalloc(&d_keys, d.n * 8 + 8));
    CHECK(cudaMalloc(&d_queries, batch * 8 + 8));
    CHECK(cudaMalloc(&d_mask, batch + 1));
    CHECK(cudaMemset(d_filter, 0, words * 4));

    // pierwsze uruchomienie kernela jest wolniejsze, wiec robimy je przed pomiarem
    build_kernel<<<1, 32>>>(d_filter, p.type, p.m, p.k, d_keys, 0);
    query_kernel<<<1, 32>>>(d_filter, p.type, p.m, p.k, d_queries, d_mask, 0);
    CHECK(cudaDeviceSynchronize());

    timer_start();
    CHECK(cudaMemcpy(d_keys, d.keys.data(), d.n * 8, cudaMemcpyHostToDevice));
    t.in += timer_stop();

    timer_start();
    if (d.n > 0) {
        build_kernel<<<(d.n + bs - 1) / bs, bs>>>(d_filter, p.type, p.m, p.k, d_keys, d.n);
        CHECK(cudaGetLastError());
    }
    t.build = timer_stop();

    // zapytania wysylamy partiami
    std::vector<uint8_t> mask(d.q);
    for (uint64_t off = 0; off < d.q; off += batch) {
        uint64_t cnt = batch;
        if (off + cnt > d.q)
            cnt = d.q - off;

        timer_start();
        CHECK(cudaMemcpy(d_queries, d.queries.data() + off, cnt * 8, cudaMemcpyHostToDevice));
        t.in += timer_stop();

        timer_start();
        query_kernel<<<(cnt + bs - 1) / bs, bs>>>(d_filter, p.type, p.m, p.k, d_queries, d_mask, cnt);
        CHECK(cudaGetLastError());
        t.query += timer_stop();

        timer_start();
        CHECK(cudaMemcpy(mask.data() + off, d_mask, cnt, cudaMemcpyDeviceToHost));
        t.out += timer_stop();
    }
    CHECK(cudaDeviceSynchronize());
    t.total = now() - start;

    // filtr kopiujemy tylko zeby moc go zapisac i porownac
    std::vector<uint32_t> filter(words);
    CHECK(cudaMemcpy(filter.data(), d_filter, words * 4, cudaMemcpyDeviceToHost));

    cudaFree(d_filter);
    cudaFree(d_keys);
    cudaFree(d_queries);
    cudaFree(d_mask);

    printf("gpu: blok %d, partia %llu\n", bs, (ull)batch);
    uint64_t mem = words * 4 + d.n * 8 + batch * 9; // pamiec na gpu
    return print_results("cuda", p, d, t, 1, 1, mem, mask, filter);
}
