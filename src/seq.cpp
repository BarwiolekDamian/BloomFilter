// wersja sekwencyjna (referencyjna)
#include "common.h"
#include <algorithm>

int main(int argc, char **argv)
{
    Params p;
    if (!read_args(argc, argv, p))
        return 1;

    Times t;
    double start = now();
    Data d;
    if (!load_data(p.input, d))
        return 1;
    t.load = now() - start;
    set_size(p, d.n);

    std::vector<uint32_t> filter(p.m / 32, 0);
    double t0 = now();
    for (uint64_t i = 0; i < d.n; i++)
        insert_key(filter.data(), p.type, p.m, p.k, d.keys[i]);
    t.build = now() - t0;

    std::vector<uint8_t> mask(d.q);
    t0 = now();
    for (uint64_t i = 0; i < d.q; i++)
        mask[i] = check_key(filter.data(), p.type, p.m, p.k, d.queries[i]);
    t.query = now() - t0;
    t.total = now() - start;

    // dokladny zbior (posortowane klucze + wyszukiwanie binarne), czas liczony osobno
    int ret = 0;
    if (p.exact) {
        t0 = now();
        std::vector<uint64_t> sorted = d.keys;
        std::sort(sorted.begin(), sorted.end());
        uint64_t wrong = 0;
        for (uint64_t i = 0; i < d.q; i++) {
            bool found = std::binary_search(sorted.begin(), sorted.end(), d.queries[i]);
            if (found != (d.truth[i] == 1))
                wrong++;
        }
        t.exact = now() - t0;
        printf("zbior dokladny: %.4f s, niezgodnosci z plikiem: %llu\n", t.exact, (ull)wrong);
        if (wrong > 0)
            ret = 1;
    }

    if (print_results("seq", p, d, t, 1, 1, filter.size() * 4, mask, filter) != 0)
        ret = 1;
    return ret;
}
