// generator danych testowych
#include "common.h"
#include <algorithm>

// generator xorshift64*
struct Rng {
    uint64_t s;
    Rng(uint64_t seed) { s = mix64(seed) | 1; }
    uint64_t next()
    {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545f4914f6cdd1dULL;
    }
    double uniform() { return (next() >> 11) / 9007199254740992.0; }
};

int main(int argc, char **argv)
{
    uint64_t n = 1000000, q = 1000000, seed = 1;
    double hit = 0.5;
    std::string out = "data.bin";

    for (int i = 1; i + 1 < argc; i += 2) {
        if (strcmp(argv[i], "-n") == 0) n = atoll(argv[i + 1]);
        else if (strcmp(argv[i], "-q") == 0) q = atoll(argv[i + 1]);
        else if (strcmp(argv[i], "-s") == 0) seed = atoll(argv[i + 1]);
        else if (strcmp(argv[i], "--hit") == 0) hit = atof(argv[i + 1]);
        else if (strcmp(argv[i], "-o") == 0) out = argv[i + 1];
        else argc = 0; // zla opcja
    }
    if (argc % 2 == 0 || hit < 0 || hit > 1) {
        printf("uzycie: %s -n klucze -q zapytania --hit udzial_trafien -s ziarno -o plik\n", argv[0]);
        return 1;
    }

    // osobne generatory dla kluczy i zapytan
    Rng rng_keys(seed * 2);
    Rng rng_queries(seed * 2 + 1);

    // klucze musza byc rozne, wiec usuwamy powtorki i losujemy brakujace
    std::vector<uint64_t> keys;
    while (keys.size() < n) {
        while (keys.size() < n)
            keys.push_back(rng_keys.next());
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    }

    std::vector<uint64_t> queries(q);
    std::vector<uint8_t> truth(q);
    uint64_t hits = 0;
    for (uint64_t i = 0; i < q; i++) {
        if (n > 0 && rng_queries.uniform() < hit) {
            queries[i] = keys[rng_queries.next() % n];
            truth[i] = 1;
            hits++;
        } else {
            // losujemy dopoki nie wyjdzie klucz spoza zbioru
            uint64_t x = rng_queries.next();
            while (std::binary_search(keys.begin(), keys.end(), x))
                x = rng_queries.next();
            queries[i] = x;
            truth[i] = 0;
        }
    }

    // mieszamy klucze, zeby nie byly wstawiane po kolei
    for (uint64_t i = n; i > 1; i--)
        std::swap(keys[i - 1], keys[rng_keys.next() % i]);

    FILE *f = fopen(out.c_str(), "wb");
    if (!f) {
        printf("nie mozna zapisac %s\n", out.c_str());
        return 1;
    }
    Header h = {MAGIC, n, q, seed, hit};
    fwrite(&h, sizeof(h), 1, f);
    if (n > 0)
        fwrite(keys.data(), 8, n, f);
    if (q > 0) {
        fwrite(queries.data(), 8, q, f);
        fwrite(truth.data(), 1, q, f);
    }
    fclose(f);

    printf("zapisano %s: n=%llu q=%llu trafien=%llu ziarno=%llu\n", out.c_str(), (ull)n, (ull)q, (ull)hits,
           (ull)seed);
    return 0;
}
