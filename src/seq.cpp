// wersja sekwencyjna (referencyjna)
#include "common.h"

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
    uint64_t batch = batch_size(p, d.q);
    for (uint64_t off = 0; off < d.q; off += batch) {
        uint64_t end = std::min(off + batch, d.q);
        t0 = now();
        for (uint64_t i = off; i < end; i++)
            mask[i] = check_key(filter.data(), p.type, p.m, p.k, d.queries[i]);
        t.batches.push_back(now() - t0);
        t.query += t.batches.back();
    }
    t.total = now() - start;

    // zbior dokladny: posortowane klucze + wyszukiwanie binarne, czasy osobno
    int ret = 0;
    if (p.exact) {
        t0 = now();
        std::vector<uint64_t> sorted = d.keys;
        std::sort(sorted.begin(), sorted.end());
        double t_sort = now() - t0;

        // sam zbior dokladny dla kazdego zapytania
        t0 = now();
        uint64_t wrong = 0;
        for (uint64_t i = 0; i < d.q; i++) {
            bool found = std::binary_search(sorted.begin(), sorted.end(), d.queries[i]);
            if (found != (d.truth[i] == 1))
                wrong++;
        }
        t.exact = t_sort + now() - t0;

        // przesiew dwuetapowy: zbior dokladny sprawdza tylko to, co przepuscil filtr
        t0 = now();
        uint64_t passed = 0;
        for (uint64_t i = 0; i < d.q; i++) {
            if (mask[i] == 1 && std::binary_search(sorted.begin(), sorted.end(), d.queries[i]))
                passed++;
        }
        t.two = t_sort + now() - t0;

        uint64_t rejected = 0;
        for (uint64_t i = 0; i < d.q; i++)
            rejected += mask[i] == 0;
        printf("zbior dokladny: %.4f s, niezgodnosci z plikiem: %llu\n", t.exact, (ull)wrong);
        printf("przesiew dwuetapowy: filtr %.4f s + zbior dokladny %.4f s, odrzucone przez filtr: %llu, "
               "potwierdzone: %llu\n", t.query, t.two, (ull)rejected, (ull)passed);
        if (wrong > 0)
            ret = 1;
    }

    if (print_results("seq", p, d, t, 1, 1, filter.size() * 4, mask, filter) != 0)
        ret = 1;
    return ret;
}
