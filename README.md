# Filtr Blooma - PRIR projekt (temat C07)

Projekt z Programowania Równoległego i Rozproszonego. Filtr Blooma do sprawdzania czy identyfikator
(np. przepływu sieciowego) jest w znanym zbiorze. Zrobiliśmy filtr klasyczny i blokowy w 4 wersjach:
sekwencyjnej, OpenMP, MPI i CUDA.

## Wymagania

- Linux albo WSL (my używaliśmy Ubuntu w WSL2)
- g++ z OpenMP, OpenMPI, CUDA (nvcc) + g++-13 bo nvcc 12.4 nie działa z gcc 15
- do wykresów python z pandas i matplotlib

## Kompilacja

```
make
```

Programy są w katalogu `bin/`. Jak nie ma karty NVIDIA to `make cpu` (bez wersji CUDA).
Karta jest ustawiona w Makefile na `sm_61` (GTX 1080), dla innej trzeba zmienić.

## Uruchomienie

Najpierw generujemy dane:

```
./bin/datagen -n 1000000 -q 10000000 --hit 0.5 -s 1 -o dane.bin
```

(-n liczba kluczy w zbiorze, -q liczba zapytań, --hit jaka część zapytań jest w zbiorze, -s ziarno)

Plik ma nagłówek (magic, n, q, ziarno, hit), potem n kluczy (`uint64`), q zapytań (`uint64`)
i q bajtów z prawdziwą odpowiedzią (1 - zapytanie jest w zbiorze). Klucze są losowane innym
generatorem niż zapytania (ziarno*2 i ziarno*2+1), zapytania spoza zbioru są sprawdzane,
że naprawdę go nie ma. To samo ziarno daje zawsze ten sam plik.

Potem każda wersja na tych samych danych:

```
./bin/bloom_seq -i dane.bin
./bin/bloom_omp -i dane.bin -p 6
mpirun -np 4 ./bin/bloom_mpi -i dane.bin
./bin/bloom_cuda -i dane.bin
```

Wszystkie wersje powinny wypisać takie same TP, FP, TN, FN, różnią się tylko czasy.

Opcje (`-h` wypisuje listę):

- `-t classic` albo `-t blocked` - typ filtra
- `-b 10` - ile bitów filtra na jeden klucz
- `-m` - rozmiar filtra w bitach (zamiast -b)
- `-k` - liczba funkcji haszujących, domyślnie optymalna
- `-o plik` - zapisuje odpowiedzi (1 bajt na zapytanie)
- `-f plik` - zapisuje filtr
- `-c plik.csv` - dopisuje wynik do csv
- `-p` - liczba wątków (OpenMP)
- `--build atomic` / `--build local` - sposób budowania filtra (OpenMP)
- `--batch x` - zapytania są przetwarzane partiami po x (wszystkie wersje, 0 = wszystkie naraz)
- `--block` - liczba wątków w bloku (CUDA)
- `--exact` - dodatkowo sprawdza wynik dokładnym zbiorem i liczy przesiew dwuetapowy (tylko seq)

## Co wypisuje program

- TP - klucz jest w zbiorze i filtr mówi że jest
- FP - klucza nie ma a filtr mówi że może być (fałszywe trafienie)
- TN - klucza nie ma i filtr mówi że nie ma
- FN - klucz jest a filtr mówi że nie ma, to musi być zawsze 0
- FPR - FP / (FP + TN), zmierzony i z wzoru
- czasy: wczytanie pliku, budowa filtra, rozesłanie filtra (MPI), wejście/wyjście (MPI - rozdzielenie
  zapytań i zebranie wyników, CUDA - kopiowanie na kartę i z karty), zapytania, całość
- partie: ile ich było, mediana i P95 czasu jednej partii. W seq i OpenMP to sam czas sprawdzania,
  w MPI i CUDA razem z rozdzieleniem/kopiowaniem i zebraniem wyników
- z `--exact`: czas samego zbioru dokładnego dla wszystkich zapytań oraz przesiew dwuetapowy
  (filtr, a potem zbiór dokładny tylko dla odpowiedzi "może być") i ile zapytań filtr odrzucił

## Testy

```
bash tests/run_tests.sh
```

Skrypt generuje kilka zestawów danych (też takie jak pusty zbiór, brak zapytań, mało zapytań)
i sprawdza czy wszystkie wersje dają taki sam filtr i takie same odpowiedzi jak wersja sekwencyjna.

## Pomiary

```
bash scripts/env_info.sh
bash scripts/run_experiments.sh
python scripts/plot.py
```

`env_info.sh` zapisuje informacje o komputerze, `run_experiments.sh` robi pomiary (każda konfiguracja
1 raz na rozgrzewkę i 5 razy pomiar, każdy pomiar to osobne uruchomienie programu; końcowe pomiary robiliśmy z `REPS=7`), wyniki są
w `results/raw/`. `plot.py` robi wykresy do `results/plots/` i tabelki w `results/`.
U nas `plot.py` odpalaliśmy pythonem z Windowsa.

Można puścić tylko wybrane kroki, np. `bash scripts/run_experiments.sh e2 e6`. Każdy krok najpierw
kasuje swoje stare pliki csv. Całość trwa długo (około godziny), lepiej nic wtedy nie robić na komputerze.

| krok | co mierzy | pliki |
|---|---|---|
| e1 | FPR zmierzony i z wzoru dla 2-24 bitów na klucz, 5 ziaren | `e1_fpr.csv` |
| e2 | klasyczny vs blokowy przy tym samym FPR (1%, 0,1%, 0,01%) - pamięć i zapytania/s we wszystkich wersjach | `e2_calib.csv`, `e2_test.csv` |
| e3 | OpenMP 1-12 wątków, budowa atomic i local | `e3_omp.csv` |
| e4 | MPI 1-12 procesów, czas rozesłania filtra | `e4_mpi.csv` |
| e5 | CUDA - rozmiar bloku i partii | `e5_cuda_block.csv`, `e5_cuda_batch.csv` |
| e6 | udział trafień 0-1 we wszystkich wersjach | `e6_hit.csv` |
| e7 | rozmiar partii 1e3-1e7 we wszystkich wersjach, czas jednej partii (mediana, P95) | `e7_batch.csv` |
| e8 | wersja sekwencyjna | `e8_seq.csv` |
| e9 | przesiew dwuetapowy dla różnego udziału trafień | `e9_two.csv` |
| e10 | zapełnienie (4-24 bity na klucz), rozmiar filtra 0,25-25 MB, liczba zapytań na GPU | `e10_*.csv` |

W e2 rozmiar filtra dobieramy na osobnym pliku kalibracyjnym (inne ziarno, same zapytania spoza zbioru):
bierzemy najmniejszy filtr, który ma FPR nie większy niż docelowy. FPR podajemy już na danych testowych,
żeby wynik nie był dopasowany do danych, na których dobieraliśmy rozmiar.

Ustawienia (zmienne przed poleceniem): `N` i `Q` - rozmiar danych (domyślnie 2e6 i 2e7), `REPS` - liczba
pomiarów (5), `P_OMP`, `P_MPI` - wątki i procesy w krokach e2, e6, e7, e10 (6), `BS` - blok CUDA (128),
`DATA_DIR` - gdzie trzymać dane (`~/prir_data`), `OUT` - katalog na csv (`results/raw`).
Przykład: `REPS=10 bash scripts/run_experiments.sh e3`.

MPI uruchamiamy na jednym komputerze, więc wszystkie wyniki MPI są lokalne (nie jest to skalowanie
na klastrze).

## Pliki

- `include/common.h` - wspólne funkcje: haszowanie, dodawanie i sprawdzanie klucza, wczytywanie danych,
  wypisywanie wyników
- `src/datagen.cpp` - generator danych
- `src/seq.cpp` - wersja sekwencyjna
- `src/omp.cpp` - wersja OpenMP
- `src/mpi.cpp` - wersja MPI
- `src/cuda.cu` - wersja CUDA
- `tests/run_tests.sh` - testy
- `scripts/` - pomiary i wykresy

## Jak to działa

Z każdego klucza (liczba 64-bit) liczymy dwa hashe h1 i h2. W filtrze klasycznym klucz ustawia k bitów
na pozycjach (h1 + i*h2) mod m. W filtrze blokowym h1 wybiera blok 512 bitów (jedna linia cache)
i wszystkie bity klucza są w tym bloku, dzięki temu jest jeden odczyt z pamięci zamiast k, ale FPR jest
trochę większy.

- OpenMP - zapytania dzielone między wątki, filtr budowany z `atomic` albo każdy wątek ma swoją kopię
  i na końcu robimy OR
- MPI - proces 0 buduje filtr i wysyła go do wszystkich (`MPI_Bcast`), zapytania są rozdzielane
  przez `MPI_Scatterv` a wyniki zbierane przez `MPI_Gatherv`
- CUDA - jeden wątek na klucz przy budowie (`atomicOr`), jeden wątek na zapytanie przy sprawdzaniu

Haszowanie i operacje na bitach są napisane przez nas. Z biblioteki standardowej używamy tylko
`std::sort` i `std::binary_search` w zbiorze dokładnym (sprawdzanie wyników, czas liczony osobno)
i w generatorze danych.

## Podział pracy

Damian Barwiołek (D/142949):

- wspólne funkcje w `common.h` (haszowanie, filtr klasyczny, wczytywanie danych, wypisywanie wyników)
- generator danych (`datagen`)
- wersja sekwencyjna i zbiór dokładny z przesiewem dwuetapowym
- wersja OpenMP (budowa atomic i z lokalnymi kopiami)
- testy poprawności (`tests/run_tests.sh`)

Maksymilian Toczek (D/143032):

- filtr blokowy i wzór na jego FPR
- wersja MPI (rozsyłanie filtra, partie zapytań)
- wersja CUDA (kernele, partie, pomiar czasów na karcie)
- skrypty pomiarów i wykresów (`scripts/`)

Razem: format danych, dobór eksperymentów, analiza wyników i sprawozdanie. Każdy przejrzał kod drugiej
osoby, tak żeby obaj rozumieli wszystkie wersje.
