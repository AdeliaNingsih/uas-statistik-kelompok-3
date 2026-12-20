from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

# Lokasi folder anggota 2
BASE_DIR = Path(__file__).resolve().parent

# Gunakan dataset hasil benchmark anggota 1
FILE_DATA = BASE_DIR.parent / "anggota 1" / "data_benchmark_replikasi.csv"

# Nama metode dan kolom
kolom = {
    "For-Loop": "For_Loop_ms",
    "List Comprehension": "List_Comprehension_ms",
    "NumPy": "NumPy_Vectorized_ms"
}

# 1. PEMERIKSAAN DATA
df = pd.read_csv(FILE_DATA)

waktu = df[list(kolom.values())]

print("PEMERIKSAAN DATA")
print("Kolom         :", list(df.columns))
print("Jumlah baris  :", len(df))
print("Data kosong   :", df.isnull().sum().sum())
print("Nilai <= 0    :", (waktu <= 0).sum().sum())
print("Baris duplikat:", df.duplicated().sum())
print("Nilai maksimum:", waktu.max().max(), "ms")

if df.isnull().sum().sum() > 0:
    raise ValueError("Dataset memiliki data kosong.")

if (waktu <= 0).sum().sum() > 0:
    raise ValueError("Ada waktu pengukuran yang kurang dari atau sama dengan nol.")

# Simpan salinan dataset yang digunakan
df.to_csv(BASE_DIR / "dataset_bersih.csv", index=False)


# 2. STATISTIK DESKRIPTIF + OUTLIER (IQR)
hasil = {}
outlier = []

for nama, k in kolom.items():
    x = df[k]

    n = len(x)
    m = x.mean()
    sd = x.std(ddof=1)

    q1 = x.quantile(0.25)
    q3 = x.quantile(0.75)
    iqr = q3 - q1

    bawah = q1 - 1.5 * iqr
    atas = q3 + 1.5 * iqr

    mask = (x < bawah) | (x > atas)

    t = stats.t.ppf(0.975, n - 1)
    se = sd / np.sqrt(n)

    hasil[nama] = {
        "n": n,
        "Mean": m,
        "Median": x.median(),
        "SD": sd,
        "Varians": x.var(ddof=1),
        "Min": x.min(),
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "Maks": x.max(),
        "Skewness": stats.skew(x, bias=False),
        "CV (%)": sd / m * 100,
        "CI bawah": m - t * se,
        "CI atas": m + t * se,
        "Jumlah outlier": int(mask.sum())
    }

    for run, nilai in zip(df.loc[mask, "Run"], x[mask]):
        posisi = "bawah" if nilai < bawah else "atas"
        outlier.append({
            "Metode": nama,
            "Run": run,
            "Nilai (ms)": nilai,
            "Posisi": posisi
        })

tabel = pd.DataFrame(hasil).round(4)

print("\nSTATISTIK DESKRIPTIF")
print(tabel)

print("\nOUTLIER")
print(pd.DataFrame(outlier))

tabel.to_csv(BASE_DIR / "statistik_deskriptif.csv")
pd.DataFrame(outlier).to_csv(
    BASE_DIR / "outlier.csv", index=False
)


# 3. GRAFIK
warna = ["#C0504D", "#4F81BD", "#9BBB59"]

# Boxplot
fig, ax = plt.subplots(1, 3, figsize=(11, 4))

for a, (nama, k), w in zip(ax, kolom.items(), warna):
    a.boxplot(
        df[k],
        patch_artist=True,
        boxprops=dict(facecolor=w, alpha=0.6),
        medianprops=dict(color="black")
    )
    a.set_title(nama)
    a.set_xticks([])
    a.set_ylabel("Waktu (ms)")

fig.suptitle("Boxplot Waktu Komputasi")
fig.tight_layout()
fig.savefig(BASE_DIR / "boxplot.png", dpi=200)
plt.close(fig)


# Histogram
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))

for a, (nama, k), w in zip(ax, kolom.items(), warna):
    a.hist(df[k], bins=10, color=w, edgecolor="white")
    a.axvline(df[k].mean(), color="black", ls="--", label="Mean")
    a.axvline(df[k].median(), color="red", ls=":", label="Median")
    a.set_title(nama)
    a.set_xlabel("Waktu (ms)")
    a.set_ylabel("Frekuensi")
    a.legend()

fig.tight_layout()
fig.savefig(BASE_DIR / "histogram.png", dpi=200)
plt.close(fig)


# Rata-rata dan 95% Confidence Interval
fig, a = plt.subplots(figsize=(6, 4))

for i, (nama, k) in enumerate(kolom.items()):
    mean = hasil[nama]["Mean"]
    bawah = hasil[nama]["CI bawah"]
    atas = hasil[nama]["CI atas"]

    a.errorbar(
        i,
        mean,
        yerr=[[mean - bawah], [atas - mean]],
        fmt="o",
        capsize=7,
        color=warna[i]
    )

a.set_xticks(range(3))
a.set_xticklabels(kolom.keys())
a.set_yscale("log")
a.set_ylabel("Rata-rata (ms, skala log)")
a.set_title("Rata-rata dan 95% CI")

fig.tight_layout()
fig.savefig(BASE_DIR / "ci_plot.png", dpi=200)
plt.close(fig)


# Waktu per run
fig, a = plt.subplots(figsize=(8, 4))

for (nama, k), w in zip(kolom.items(), warna):
    a.plot(
        df["Run"],
        df[k],
        marker="o",
        ms=3,
        label=nama,
        color=w
    )

a.set_yscale("log")
a.set_xlabel("Nomor run")
a.set_ylabel("Waktu (ms, skala log)")
a.legend()

fig.tight_layout()
fig.savefig(BASE_DIR / "run_chart.png", dpi=200)
plt.close(fig)

print("\nSelesai!")
print("Dataset, tabel statistik, outlier, dan 4 grafik tersimpan di folder anggota 2.")
