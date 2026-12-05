# rysuje wykresy z plikow results/raw/*.csv
# uruchomienie: python scripts/plot.py

import os
import pandas as pd
import matplotlib.pyplot as plt

RAW = "results/raw/"
OUT = "results/plots/"
os.makedirs(OUT, exist_ok=True)

names = {"classic": "klasyczny", "blocked": "blokowy"}


def read(name):
    if not os.path.exists(RAW + name):
        print("brak", name)
        return None
    return pd.read_csv(RAW + name)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT + name, dpi=120)
    plt.close(fig)
    print("zapisano", name)


# przyspieszenie i efektywnosc, czas = mediana z pomiarow
def speedup(ax1, ax2, df, column, label):
    t = df.groupby("workers")[column].median()
    s = t[1] / t
    ax1.plot(s.index, s.values, "o-", label=label)
    ax2.plot(s.index, s.values / s.index, "o-", label=label)


def speedup_axes(ax1, ax2, pmax, xlabel):
    ax1.plot([1, pmax], [1, pmax], "k--", label="idealne")
    ax1.set_ylabel("przyspieszenie S(p)")
    ax2.set_ylabel("efektywnosc E(p)")
    ax2.set_ylim(0, 1.2)
    for ax in (ax1, ax2):
        ax.axvspan(6.5, pmax + 0.5, color="gray", alpha=0.15)  # hyper-threading
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)


# e1 - fpr
df = read("e1_fpr.csv")
if df is not None:
    df["b"] = df["bpk"].round()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for typ in ["classic", "blocked"]:
        g = df[df["type"] == typ].groupby("b")
        med = g["fpr"].median()
        err = [med - g["fpr"].min(), g["fpr"].max() - med]
        ax.errorbar(med.index, med.values, yerr=err, fmt="o", capsize=3, label=names[typ] + " - pomiar")
        ax.plot(med.index, g["fpr_theory"].first(), "--", label=names[typ] + " - teoria")
    ax.set_yscale("log")
    ax.set_xlabel("bity na klucz")
    ax.set_ylabel("FPR")
    ax.set_title("FPR (n=1e6, 5 ziaren)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    save(fig, "e1_fpr.png")

# e3 - openmp
omp = read("e3_omp.csv")
if omp is not None:
    pmax = omp["workers"].max()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for typ in ["classic", "blocked"]:
        df = omp[(omp["type"] == typ) & (omp["build_mode"] == "atomic")]
        speedup(ax1, ax2, df, "t_query", names[typ])
    speedup_axes(ax1, ax2, pmax, "liczba watkow")
    fig.suptitle("OpenMP - zapytania")
    save(fig, "e3_omp_query.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for typ in ["classic", "blocked"]:
        for build in ["atomic", "local"]:
            df = omp[(omp["type"] == typ) & (omp["build_mode"] == build)]
            speedup(ax1, ax2, df, "t_build", names[typ] + " " + build)
    speedup_axes(ax1, ax2, pmax, "liczba watkow")
    fig.suptitle("OpenMP - budowa filtra")
    save(fig, "e3_omp_build.png")

# e4 - mpi
mpi = read("e4_mpi.csv")
if mpi is not None:
    pmax = mpi["workers"].max()
    if mpi["nodes"].max() == 1:
        where = "lokalnie, 1 komputer"
    else:
        where = str(mpi["nodes"].max()) + " komputery"
    mpi["t_after"] = mpi["t_in"] + mpi["t_query"] + mpi["t_out"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for typ in ["classic", "blocked"]:
        df = mpi[mpi["type"] == typ]
        speedup(ax1, ax2, df, "t_query", names[typ] + " - zapytania")
        speedup(ax1, ax2, df, "t_after", names[typ] + " - z rozdzieleniem i zebraniem")
    speedup_axes(ax1, ax2, pmax, "liczba procesow")
    fig.suptitle("MPI (" + where + ")")
    save(fig, "e4_mpi_speedup.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for typ in ["classic", "blocked"]:
        g = mpi[mpi["type"] == typ].groupby("workers")
        ax1.plot(g["t_dist"].median() * 1000, "o-", label=names[typ])
        ax2.plot((mpi["q"].iloc[0] / g["t_after"].median()) / 1e6, "o-", label=names[typ])
    ax1.set_title("czas rozeslania filtra (%.1f MB)" % (mpi["m"].iloc[0] / 8e6))
    ax1.set_ylabel("ms")
    ax2.set_title("zapytania po rozeslaniu filtra")
    ax2.set_ylabel("mln zapytan/s")
    for ax in (ax1, ax2):
        ax.set_xlabel("liczba procesow")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("MPI (" + where + ")")
    save(fig, "e4_mpi_dist.png")

# e5 - cuda
cuda = read("e5_cuda_block.csv")
if cuda is not None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for typ in ["classic", "blocked"]:
        g = cuda[cuda["type"] == typ].groupby("block")["qps"].median() / 1e9
        ax.plot(g.index, g.values, "o-", label=names[typ])
    ax.set_xscale("log", base=2)
    ax.set_xlabel("watki w bloku")
    ax.set_ylabel("mld zapytan/s (sam kernel)")
    ax.set_title("CUDA - rozmiar bloku")
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, "e5_cuda_block.png")

batch = read("e5_cuda_batch.csv")
if batch is not None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, typ in zip(axes, ["classic", "blocked"]):
        g = batch[batch["type"] == typ].groupby("batch")[["t_in", "t_query", "t_out"]].median() * 1000
        # batch 0 to wszystko naraz, przesuwamy na koniec
        g = pd.concat([g[g.index > 0], g[g.index == 0]])
        labels = [str(b) if b > 0 else "wszystko" for b in g.index]
        x = range(len(g))
        ax.bar(x, g["t_in"], label="kopiowanie na gpu")
        ax.bar(x, g["t_query"], bottom=g["t_in"], label="kernel")
        ax.bar(x, g["t_out"], bottom=g["t_in"] + g["t_query"], label="kopiowanie maski")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels)
        ax.set_xlabel("rozmiar partii")
        ax.set_ylabel("ms")
        ax.set_title(names[typ])
        ax.legend(fontsize=8)
    fig.suptitle("CUDA - czasy a rozmiar partii")
    save(fig, "e5_cuda_batch.png")

# podsumowanie - najlepsza konfiguracja kazdej wersji
seq = read("e8_seq.csv")
rows = []
for typ in ["classic", "blocked"]:
    cases = []
    if seq is not None:
        cases.append(("seq", seq[seq["type"] == typ], "workers"))
    if omp is not None:
        cases.append(("omp", omp[(omp["type"] == typ) & (omp["build_mode"] == "atomic")], "workers"))
    if mpi is not None:
        cases.append(("mpi (lokalnie)", mpi[mpi["type"] == typ], "workers"))
    if cuda is not None:
        cases.append(("cuda", cuda[cuda["type"] == typ], "block"))
    for name, df, col in cases:
        med = df.groupby(col)["t_query"].median()
        best = med.idxmin()
        d = df[df[col] == best]
        rows.append({
            "wersja": name,
            "filtr": names[typ],
            "konfiguracja": col + "=" + str(int(best)),
            "zapytania_ms": round(d["t_query"].median() * 1000, 2),
            "q25_ms": round(d["t_query"].quantile(0.25) * 1000, 2),
            "q75_ms": round(d["t_query"].quantile(0.75) * 1000, 2),
            "mln_zapytan_s": round(d["q"].iloc[0] / d["t_query"].median() / 1e6, 1),
            "calosc_ms": round(d["t_total"].median() * 1000, 1),
            "pamiec_MB": round(d["mem_bytes"].iloc[0] / 1e6, 2),
        })

if rows:
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))
    summary.to_csv("results/summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, typ in zip(axes, ["classic", "blocked"]):
        s = summary[summary["filtr"] == names[typ]]
        ax.bar(s["wersja"], s["mln_zapytan_s"])
        ax.set_yscale("log")
        ax.set_ylabel("mln zapytan/s")
        ax.set_title(names[typ])
    fig.suptitle("porownanie wersji (najlepsze konfiguracje)")
    save(fig, "e8_summary.png")
