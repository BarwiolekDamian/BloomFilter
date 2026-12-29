# rysuje wykresy z plikow results/raw/*.csv
# uruchomienie: python scripts/plot.py

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RAW = "results/raw/"
OUT = "results/plots/"
os.makedirs(OUT, exist_ok=True)
REPORT = "report/wykresy/"
os.makedirs(REPORT, exist_ok=True)

names = {"classic": "klasyczny", "blocked": "blokowy"}
versions = {"seq": "sekwencyjna", "omp": "OpenMP", "mpi": "MPI (lokalnie)", "cuda": "CUDA"}


def read(name):
    if not os.path.exists(RAW + name):
        print("brak", name)
        return None
    return pd.read_csv(RAW + name)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT + name, dpi=120)
    # kopia do sprawozdania, zeby wszystko bylo w jednym miejscu
    fig.savefig(REPORT + name, dpi=120)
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
    ax2.set_ylabel("efektywność E(p)")
    ax2.set_ylim(0, 1.2)
    for ax in (ax1, ax2):
        # szare tlo = wiecej watkow niz rdzeni (hyper-threading)
        ax.axvspan(6.5, pmax + 0.5, color="gray", alpha=0.15)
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
    speedup_axes(ax1, ax2, pmax, "liczba wątków")
    fig.suptitle("OpenMP - zapytania")
    save(fig, "e3_omp_query.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for typ in ["classic", "blocked"]:
        for build in ["atomic", "local"]:
            df = omp[(omp["type"] == typ) & (omp["build_mode"] == build)]
            speedup(ax1, ax2, df, "t_build", names[typ] + " " + build)
    speedup_axes(ax1, ax2, pmax, "liczba wątków")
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
    speedup_axes(ax1, ax2, pmax, "liczba procesów")
    fig.suptitle("MPI (" + where + ")")
    save(fig, "e4_mpi_speedup.png")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for typ in ["classic", "blocked"]:
        g = mpi[mpi["type"] == typ].groupby("workers")
        ax1.plot(g["t_dist"].median() * 1000, "o-", label=names[typ])
        ax2.plot((mpi["q"].iloc[0] / g["t_after"].median()) / 1e6, "o-", label=names[typ])
    ax1.set_title("czas rozesłania filtra (%.1f MB)" % (mpi["m"].iloc[0] / 8e6))
    ax1.set_ylabel("ms")
    ax2.set_title("zapytania po rozesłaniu filtra")
    ax2.set_ylabel("mln zapytań/s")
    for ax in (ax1, ax2):
        ax.set_xlabel("liczba procesów")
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
    ax.set_xlabel("wątki w bloku")
    ax.set_ylabel("mld zapytań/s (sam kernel)")
    ax.set_title("CUDA - rozmiar bloku")
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, "e5_cuda_block.png")

batch = read("e5_cuda_batch.csv")
if batch is not None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, typ in zip(axes, ["classic", "blocked"]):
        g = batch[batch["type"] == typ].groupby("batch")[["t_in", "t_query", "t_out"]].median() * 1000
        # partia 0 (wszystko naraz) na koniec wykresu
        g = pd.concat([g[g.index > 0], g[g.index == 0]])
        labels = [str(b) if b > 0 else "wszystko" for b in g.index]
        x = range(len(g))
        ax.bar(x, g["t_in"], label="kopiowanie na GPU")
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

# zapytania/s liczone razem z rozdzieleniem (mpi) albo kopiowaniem (cuda) i zebraniem wynikow
def add_full(df):
    df["t_full"] = df["t_in"] + df["t_query"] + df["t_out"]
    df["mqps_full"] = df["q"] / df["t_full"] / 1e6
    return df


# linia dla kazdej wersji, osobny wykres dla kazdego typu filtra
def per_version(df, xcol, ycol, xlabel, ylabel, title, name, logx=False, logy=True):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, typ in zip(axes, ["classic", "blocked"]):
        for v in versions:
            d = df[(df["type"] == typ) & (df["version"] == v)]
            if len(d) == 0:
                continue
            g = d.groupby(xcol)[ycol].median()
            ax.plot(g.index, g.values, "o-", label=versions[v])
        if logx:
            ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_title(names[typ])
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title)
    save(fig, name)


# e2 - porownanie przy tym samym fpr
e2 = read("e2_test.csv")
if e2 is not None:
    e2 = add_full(e2)
    targets = [0.01, 0.001, 0.0001]
    # do kazdego pomiaru przypisujemy najblizszy (w skali log) docelowy fpr
    e2["target"] = [min(targets, key=lambda t: abs(np.log10(max(f, 1e-9)) - np.log10(t))) for f in e2["fpr"]]
    rows = []
    for target in targets:
        for typ in ["classic", "blocked"]:
            d = e2[(e2["target"] == target) & (e2["type"] == typ)]
            if len(d) == 0:
                continue
            row = {
                "fpr_docelowy": target,
                "filtr": names[typ],
                "bity_na_klucz": round(d["bpk"].iloc[0], 2),
                "k": d["k"].iloc[0],
                "pamiec_filtra_MB": round(d["m"].iloc[0] / 8e6, 3),
                "fpr_test": d["fpr"].iloc[0],
            }
            for v in versions:
                dv = d[d["version"] == v]
                if len(dv) > 0:
                    row["mln_q_s_" + v] = round(dv["q"].iloc[0] / dv["t_query"].median() / 1e6, 1)
                    row["mln_q_s_z_transf_" + v] = round(dv["mqps_full"].median(), 1)
            rows.append(row)
    e2s = pd.DataFrame(rows)
    print(e2s.to_string(index=False))
    e2s.to_csv("results/e2_summary.csv", index=False)

    labels = ["%g%%" % (t * 100) for t in targets]
    x = np.arange(len(targets))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, typ in enumerate(["classic", "blocked"]):
        s = e2s[e2s["filtr"] == names[typ]].set_index("fpr_docelowy").reindex(targets)
        ax.bar(x + (i - 0.5) * 0.35, s["bity_na_klucz"], 0.35, label=names[typ])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("docelowy FPR")
    ax.set_ylabel("bity na klucz (pamięć)")
    ax.set_title("pamięć potrzebna do uzyskania tego samego FPR")
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    save(fig, "e2_memory.png")

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, v in zip(axes, versions):
        for i, typ in enumerate(["classic", "blocked"]):
            s = e2s[e2s["filtr"] == names[typ]].set_index("fpr_docelowy").reindex(targets)
            if "mln_q_s_" + v in s:
                ax.bar(x + (i - 0.5) * 0.35, s["mln_q_s_" + v], 0.35, label=names[typ])
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(versions[v])
        ax.set_xlabel("docelowy FPR")
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("mln zapytań/s (rdzeń)")
    axes[0].legend(fontsize=8)
    fig.suptitle("szybkość przy tym samym FPR")
    save(fig, "e2_speed.png")

# e6 - udzial trafien
e6 = read("e6_hit.csv")
if e6 is not None:
    e6 = add_full(e6)
    per_version(e6, "hit", "mqps_full", "udział trafień", "mln zapytań/s",
                "wpływ udziału trafień (z transferami i komunikacją)", "e6_hit.png")

# e7 - wielkosc partii
e7 = read("e7_batch.csv")
if e7 is not None:
    e7 = add_full(e7)
    # partia 0 = wszystkie zapytania naraz
    e7["batch_real"] = e7["batch"].where(e7["batch"] > 0, e7["q"])
    per_version(e7, "batch_real", "mqps_full", "rozmiar partii", "mln zapytań/s",
                "przepustowość a rozmiar partii (z transferami i komunikacją)", "e7_batch.png", logx=True)

    # p95 ma sens tylko przy wielu partiach w jednym uruchomieniu
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, typ in zip(axes, ["classic", "blocked"]):
        for v in versions:
            d = e7[(e7["type"] == typ) & (e7["version"] == v) & (e7["batches"] >= 20)]
            if len(d) == 0:
                continue
            g = d.groupby("batch_real")[["t_batch_med", "t_batch_p95"]].median() * 1000
            line = ax.plot(g.index, g["t_batch_med"], "o-", label=versions[v] + " mediana")
            ax.plot(g.index, g["t_batch_p95"], "x--", color=line[0].get_color(), label=versions[v] + " P95")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("rozmiar partii")
        ax.set_title(names[typ])
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("czas jednej partii [ms]")
    fig.suptitle("czas pojedynczej partii (tylko uruchomienia z co najmniej 20 partiami)")
    save(fig, "e7_batch_latency.png")

# e9 - przesiew dwuetapowy
e9 = read("e9_two.csv")
if e9 is not None:
    e9["rejected"] = (e9["tn"] + e9["fn"]) / e9["q"] * 100
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, typ in zip(axes, ["classic", "blocked"]):
        g = e9[e9["type"] == typ].groupby("hit")[["t_exact", "t_query", "t_two", "rejected"]].median()
        x = np.arange(len(g))
        ax.bar(x - 0.2, g["t_exact"], 0.4, label="tylko zbiór dokładny")
        ax.bar(x + 0.2, g["t_query"], 0.4, label="filtr")
        ax.bar(x + 0.2, g["t_two"], 0.4, bottom=g["t_query"], label="zbiór dokładny po filtrze")
        for i, r in enumerate(g["rejected"]):
            ax.text(i + 0.2, g["t_query"].iloc[i] + g["t_two"].iloc[i], "odrzucone\n%.0f%%" % r,
                    ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(["hit=%g" % h for h in g.index])
        ax.set_title(names[typ])
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("czas [s]")
    fig.suptitle("przesiew dwuetapowy (wersja sekwencyjna)")
    save(fig, "e9_two_stage.png")

# e10 - zapelnienie i rozmiar
fill = read("e10_fill.csv")
if fill is not None:
    fill = add_full(fill)
    fill["b"] = fill["bpk"].round()
    per_version(fill, "b", "mqps_full", "bity na klucz (pamięć filtra)", "mln zapytań/s",
                "szybkość a zapełnienie filtra", "e10_fill.png")

size = read("e10_size.csv")
if size is not None:
    size = add_full(size)
    size["filter_mb"] = size["m"] / 8e6
    per_version(size, "filter_mb", "mqps_full", "rozmiar filtra [MB]", "mln zapytań/s",
                "szybkość a rozmiar filtra (L2 GPU 2 MB, L3 CPU 12 MB)", "e10_size.png", logx=True)

gq = read("e10_gpu_q.csv")
if gq is not None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for typ in ["classic", "blocked"]:
        g = gq[gq["type"] == typ].groupby("q")[["t_in", "t_query", "t_out"]].median()
        ax.plot(g.index, g.index / g["t_query"] / 1e9, "o-", label=names[typ] + " - sam kernel")
        ax.plot(g.index, g.index / (g["t_in"] + g["t_query"] + g["t_out"]) / 1e9, "x--",
                label=names[typ] + " - z kopiowaniem")
    ax.set_xscale("log")
    ax.set_xlabel("liczba zapytań")
    ax.set_ylabel("mld zapytań/s")
    ax.set_title("CUDA - rozmiar danych")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    save(fig, "e10_gpu_q.png")

# przyspieszenie calego programu, razem z wczytaniem i budowa
if omp is not None and mpi is not None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for typ in ["classic", "blocked"]:
        speedup(ax1, ax2, omp[(omp["type"] == typ) & (omp["build_mode"] == "atomic")], "t_total",
                "OpenMP " + names[typ])
        speedup(ax1, ax2, mpi[mpi["type"] == typ], "t_total", "MPI (lokalnie) " + names[typ])
    speedup_axes(ax1, ax2, max(omp["workers"].max(), mpi["workers"].max()), "liczba wątków / procesów")
    fig.suptitle("przyspieszenie czasu całkowitego")
    save(fig, "e34_total.png")

# narzut wersji rownoleglej przy 1 watku / 1 procesie wzgledem wersji sekwencyjnej
seq = read("e8_seq.csv")
if seq is not None and omp is not None and mpi is not None:
    rows = []
    for typ in ["classic", "blocked"]:
        t_seq = seq[seq["type"] == typ]["t_query"].median()
        t_omp = omp[(omp["type"] == typ) & (omp["workers"] == 1) & (omp["build_mode"] == "atomic")]["t_query"].median()
        t_mpi = mpi[(mpi["type"] == typ) & (mpi["workers"] == 1)]["t_query"].median()
        rows.append({"filtr": names[typ], "seq_ms": round(t_seq * 1000, 1), "omp_p1_ms": round(t_omp * 1000, 1),
                     "mpi_p1_ms": round(t_mpi * 1000, 1)})
    overhead = pd.DataFrame(rows)
    print(overhead.to_string(index=False))
    overhead.to_csv("results/overhead_p1.csv", index=False)

# podsumowanie - najlepsza konfiguracja kazdej wersji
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
        ax.set_ylabel("mln zapytań/s")
        ax.set_title(names[typ])
    fig.suptitle("porównanie wersji (najlepsze konfiguracje)")
    save(fig, "e8_summary.png")
