// wspolne funkcje dla wszystkich wersji
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>

// zeby funkcje dzialaly tez na gpu
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

#define CLASSIC 0
#define BLOCKED 1
#define BLOCK_BITS 512
#define MAGIC 0x31304d4f4f4c4250ULL

typedef unsigned long long ull;

// funkcja mieszajaca ze splitmix64
HD inline uint64_t mix64(uint64_t x)
{
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

HD inline void get_hashes(uint64_t key, uint64_t &h1, uint64_t &h2)
{
    h1 = mix64(key ^ 0x9e3779b97f4a7c15ULL);
    h2 = mix64(key ^ 0xc2b2ae3d27d4eb4fULL);
}

// numer i-tego bitu dla klucza
HD inline uint64_t bit_pos(int type, uint64_t h1, uint64_t h2, int i, uint64_t m)
{
    if (type == CLASSIC)
        return (h1 + i * (h2 | 1)) % m;

    // blokowy: h1 wybiera blok 512 bitow, bity w bloku to kolejne 9-bitowe kawalki h2
    // (w 64 bitach mieszcza sie tylko 7 kawalkow, potem mieszamy h2 jeszcze raz)
    uint64_t block = h1 % (m / BLOCK_BITS);
    uint64_t h = h2;
    for (int r = 0; r < i / 7; r++)
        h = mix64(h);
    return block * BLOCK_BITS + ((h >> (9 * (i % 7))) & 511);
}

HD inline bool check_key(const uint32_t *filter, int type, uint64_t m, int k, uint64_t key)
{
    uint64_t h1, h2;
    get_hashes(key, h1, h2);
    for (int i = 0; i < k; i++) {
        uint64_t pos = bit_pos(type, h1, h2, i, m);
        if ((filter[pos / 32] & (1u << (pos % 32))) == 0)
            return false;
    }
    return true;
}

inline void insert_key(uint32_t *filter, int type, uint64_t m, int k, uint64_t key)
{
    uint64_t h1, h2;
    get_hashes(key, h1, h2);
    for (int i = 0; i < k; i++) {
        uint64_t pos = bit_pos(type, h1, h2, i, m);
        filter[pos / 32] |= 1u << (pos % 32);
    }
}

inline double fpr_classic(double n, double m, int k)
{
    return pow(1 - exp(-k * n / m), k);
}

// w blokowym liczba kluczy w bloku ma rozklad poissona, liczymy srednia fpr po tym rozkladzie
inline double fpr_blocked(double n, double m, int k)
{
    double lambda = n * BLOCK_BITS / m;
    if (lambda == 0)
        return 0;
    double sum = 0;
    for (int j = 0; j < lambda + 10 * sqrt(lambda) + 20; j++) {
        double p = exp(-lambda + j * log(lambda) - lgamma(j + 1.0));
        sum += p * pow(1 - pow(1 - 1.0 / BLOCK_BITS, k * j), k);
    }
    return sum;
}

inline double now()
{
    auto t = std::chrono::steady_clock::now().time_since_epoch();
    return std::chrono::duration<double>(t).count();
}

struct Params {
    std::string input, mask_file, filter_file, csv_file;
    int type = CLASSIC;
    double bpk = 10;
    uint64_t m = 0;
    int k = 0;
    int threads = 0;
    int local = 0;
    int block = 256;
    uint64_t batch = 0;
    int exact = 0;
};

inline void usage(const char *name)
{
    printf("uzycie: %s -i plik [opcje]\n", name);
    printf("  -t classic|blocked   typ filtra\n");
    printf("  -b x                 bity na klucz (domyslnie 10)\n");
    printf("  -m x                 rozmiar filtra w bitach\n");
    printf("  -k x                 liczba funkcji haszujacych (domyslnie optymalna)\n");
    printf("  -o plik              zapis maski odpowiedzi\n");
    printf("  -f plik              zapis filtra\n");
    printf("  -c plik              dopisanie wyniku do csv\n");
    printf("  -p x                 liczba watkow (omp)\n");
    printf("  --build atomic|local sposob budowy (omp)\n");
    printf("  --block x            watki w bloku (cuda)\n");
    printf("  --batch x            rozmiar partii zapytan, 0 = wszystkie naraz\n");
    printf("  --exact              dokladny zbior i przesiew dwuetapowy (seq)\n");
}

inline bool read_args(int argc, char **argv, Params &p, bool print = true)
{
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--exact") {
            p.exact = 1;
            continue;
        }
        if (i + 1 >= argc) {
            if (print) usage(argv[0]);
            return false;
        }
        std::string v = argv[++i];
        if (a == "-i") p.input = v;
        else if (a == "-o") p.mask_file = v;
        else if (a == "-f") p.filter_file = v;
        else if (a == "-c") p.csv_file = v;
        else if (a == "-b") p.bpk = atof(v.c_str());
        else if (a == "-m") p.m = atoll(v.c_str());
        else if (a == "-k") p.k = atoi(v.c_str());
        else if (a == "-p") p.threads = atoi(v.c_str());
        else if (a == "--block") p.block = atoi(v.c_str());
        else if (a == "--batch") p.batch = atoll(v.c_str());
        else if (a == "-t" && v == "classic") p.type = CLASSIC;
        else if (a == "-t" && v == "blocked") p.type = BLOCKED;
        else if (a == "--build" && v == "atomic") p.local = 0;
        else if (a == "--build" && v == "local") p.local = 1;
        else {
            if (print) printf("zla opcja: %s %s\n", a.c_str(), v.c_str());
            return false;
        }
    }
    if (p.input == "" || p.bpk <= 0 || p.k < 0 || p.block <= 0) {
        if (print) usage(argv[0]);
        return false;
    }
    return true;
}

// m i k liczymy dopiero jak wiadomo ile jest kluczy
inline void set_size(Params &p, uint64_t n)
{
    if (p.k == 0) {
        double b = p.bpk;
        if (p.m > 0 && n > 0)
            b = (double)p.m / n;
        // optymalne k = m/n * ln2
        p.k = round(b * log(2.0));
        if (p.k < 1)
            p.k = 1;
    }
    if (p.m == 0)
        p.m = ceil(p.bpk * n);
    // zaokraglenie w gore do pelnych blokow
    p.m = (p.m + BLOCK_BITS - 1) / BLOCK_BITS * BLOCK_BITS;
    if (p.m == 0)
        p.m = BLOCK_BITS;
}

inline uint64_t batch_size(Params &p, uint64_t q)
{
    if (p.batch > 0 && p.batch < q)
        return p.batch;
    return q;
}

struct Header {
    uint64_t magic, n, q, seed;
    double hit;
};

struct Data {
    uint64_t n = 0, q = 0, seed = 0;
    double hit = 0;
    std::vector<uint64_t> keys;
    std::vector<uint64_t> queries;
    std::vector<uint8_t> truth;
};

// plik: naglowek, klucze, zapytania, prawdziwe odpowiedzi (1 = zapytanie jest w zbiorze)
inline bool load_data(std::string path, Data &d)
{
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) {
        printf("nie mozna otworzyc %s\n", path.c_str());
        return false;
    }
    Header h;
    if (fread(&h, sizeof(h), 1, f) != 1 || h.magic != MAGIC) {
        printf("zly plik %s\n", path.c_str());
        fclose(f);
        return false;
    }
    d.n = h.n;
    d.q = h.q;
    d.seed = h.seed;
    d.hit = h.hit;
    d.keys.resize(d.n);
    d.queries.resize(d.q);
    d.truth.resize(d.q);
    bool ok = true;
    if (d.n > 0)
        ok = fread(d.keys.data(), 8, d.n, f) == d.n;
    if (d.q > 0) {
        ok = ok && fread(d.queries.data(), 8, d.q, f) == d.q;
        ok = ok && fread(d.truth.data(), 1, d.q, f) == d.q;
    }
    fclose(f);
    if (!ok)
        printf("plik %s jest uciety\n", path.c_str());
    return ok;
}

inline void save_file(std::string path, const void *buf, size_t size)
{
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) {
        printf("nie mozna zapisac %s\n", path.c_str());
        return;
    }
    if (size > 0)
        fwrite(buf, 1, size, f);
    fclose(f);
}

// wszystkie czasy w sekundach
struct Times {
    double load = 0, build = 0, dist = 0, in = 0, query = 0, out = 0, total = 0;
    double exact = 0, two = 0;
    std::vector<double> batches;
};

inline double percentile(std::vector<double> v, double x)
{
    if (v.empty())
        return 0;
    std::sort(v.begin(), v.end());
    size_t i = (size_t)ceil(x * v.size());
    if (i > 0)
        i--;
    return v[i];
}

// wypisuje wyniki i zapisuje pliki, zwraca 1 jesli filtr zgubil jakis klucz
inline int print_results(const char *version, Params &p, Data &d, Times &t, int workers, int nodes,
                         uint64_t mem, std::vector<uint8_t> &mask, std::vector<uint32_t> &filter)
{
    ull tp = 0, fp = 0, tn = 0, fn = 0;
    for (uint64_t i = 0; i < d.q; i++) {
        if (d.truth[i] == 1 && mask[i] == 1) tp++;
        if (d.truth[i] == 0 && mask[i] == 1) fp++;
        if (d.truth[i] == 0 && mask[i] == 0) tn++;
        if (d.truth[i] == 1 && mask[i] == 0) fn++;
    }
    double fpr = 0;
    if (fp + tn > 0)
        fpr = (double)fp / (fp + tn);
    double theory;
    if (p.type == CLASSIC)
        theory = fpr_classic(d.n, p.m, p.k);
    else
        theory = fpr_blocked(d.n, p.m, p.k);
    double bpk = 0;
    if (d.n > 0)
        bpk = (double)p.m / d.n;
    double qps = 0;
    if (t.query > 0)
        qps = d.q / t.query;
    double med = percentile(t.batches, 0.5);
    double p95 = percentile(t.batches, 0.95);
    const char *type_name = p.type == CLASSIC ? "classic" : "blocked";

    printf("wersja: %s, procesy/watki: %d, wezly: %d, filtr: %s\n", version, workers, nodes, type_name);
    printf("n=%llu q=%llu m=%llu (%.2f MB) k=%d bity/klucz=%.2f\n", (ull)d.n, (ull)d.q, (ull)p.m,
           p.m / 8e6, p.k, bpk);
    printf("czasy [s]: wczytanie=%.4f budowa=%.4f rozeslanie=%.4f wejscie=%.4f zapytania=%.4f "
           "wyjscie=%.4f calosc=%.4f\n", t.load, t.build, t.dist, t.in, t.query, t.out, t.total);
    printf("zapytania/s: %.3e\n", qps);
    printf("partie: %d, czas partii mediana=%.6f s p95=%.6f s\n", (int)t.batches.size(), med, p95);
    printf("pamiec: %.2f MB\n", mem / 1e6);
    printf("TP=%llu FP=%llu TN=%llu FN=%llu\n", tp, fp, tn, fn);
    printf("FPR=%.6f (teoria %.6f)\n", fpr, theory);

    if (p.mask_file != "")
        save_file(p.mask_file, mask.data(), mask.size());
    if (p.filter_file != "")
        save_file(p.filter_file, filter.data(), filter.size() * 4);

    if (p.csv_file != "") {
        FILE *f = fopen(p.csv_file.c_str(), "a");
        if (f) {
            // do pustego pliku najpierw naglowek
            fseek(f, 0, SEEK_END);
            if (ftell(f) == 0)
                fprintf(f, "version,type,n,q,hit,seed,m,k,bpk,workers,nodes,build_mode,block,batch,"
                           "t_load,t_build,t_dist,t_in,t_query,t_out,t_total,t_exact,"
                           "tp,fp,tn,fn,fpr,fpr_theory,qps,mem_bytes,t_two,batches,t_batch_med,t_batch_p95\n");
            const char *build = "-";
            if (strcmp(version, "omp") == 0)
                build = p.local ? "local" : "atomic";
            int block = 0;
            if (strcmp(version, "cuda") == 0)
                block = p.block;
            fprintf(f, "%s,%s,%llu,%llu,%.4f,%llu,%llu,%d,%.4f,%d,%d,%s,%d,%llu,", version, type_name,
                    (ull)d.n, (ull)d.q, d.hit, (ull)d.seed, (ull)p.m, p.k, bpk, workers, nodes, build, block,
                    (ull)p.batch);
            fprintf(f, "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,", t.load, t.build, t.dist, t.in, t.query,
                    t.out, t.total, t.exact);
            fprintf(f, "%llu,%llu,%llu,%llu,%.8f,%.8f,%.1f,%llu,", tp, fp, tn, fn, fpr, theory, qps, (ull)mem);
            fprintf(f, "%.6f,%d,%.8f,%.8f\n", t.two, (int)t.batches.size(), med, p95);
            fclose(f);
        }
    }

    if (fn > 0) {
        printf("BLAD: filtr zgubil %llu kluczy\n", fn);
        return 1;
    }
    return 0;
}
