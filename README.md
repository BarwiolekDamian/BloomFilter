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
- `--block`, `--batch` - rozmiar bloku i partii zapytań (CUDA)
- `--exact` - dodatkowo sprawdza wynik dokładnym zbiorem (tylko seq)

## Co wypisuje program

- TP - klucz jest w zbiorze i filtr mówi że jest
- FP - klucza nie ma a filtr mówi że może być (fałszywe trafienie)
- TN - klucza nie ma i filtr mówi że nie ma
- FN - klucz jest a filtr mówi że nie ma, to musi być zawsze 0
- FPR - FP / (FP + TN), zmierzony i z wzoru
- czasy: wczytanie pliku, budowa filtra, rozesłanie filtra (MPI), wejście/wyjście (MPI - rozdzielenie
  zapytań i zebranie wyników, CUDA - kopiowanie na kartę i z karty), zapytania, całość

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
1 raz na rozgrzewkę i 5 razy pomiar), wyniki są w `results/raw/`. `plot.py` robi wykresy do
`results/plots/` i tabelkę `results/summary.csv`. U nas `plot.py` odpalaliśmy pythonem z Windowsa.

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
