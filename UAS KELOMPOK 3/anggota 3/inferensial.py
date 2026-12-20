from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon, shapiro
from itertools import combinations

# 1. Membaca dataset hasil benchmark anggota 1
BASE_DIR = Path(__file__).resolve().parent
FILE_DATA = BASE_DIR.parent / "anggota 1" / "data_benchmark_replikasi.csv"

data = pd.read_csv(FILE_DATA)

metode = [
    "For_Loop_ms",
    "List_Comprehension_ms",
    "NumPy_Vectorized_ms"
]

nama_metode = {
    "For_Loop_ms": "For-Loop",
    "List_Comprehension_ms": "List Comprehension",
    "NumPy_Vectorized_ms": "NumPy Vectorized"
}

print("=" * 60)
print("ANALISIS STATISTIK INFERENSIAL")
print("=" * 60)

# 2. Uji normalitas Shapiro-Wilk pada selisih berpasangan
print("\n1. UJI NORMALITAS SELISIH BERPASANGAN")
print("-" * 60)

for a, b in combinations(metode, 2):
    selisih = data[a] - data[b]
    statistik, p_value = shapiro(selisih)

    print(f"\n{nama_metode[a]} vs {nama_metode[b]}")
    print(f"Statistik Shapiro-Wilk : {statistik:.4f}")
    print(f"P-value                : {p_value:.6f}")

    if p_value > 0.05:
        print("Kesimpulan             : Tidak ada bukti kuat menolak normalitas.")
    else:
        print("Kesimpulan             : Selisih tidak berdistribusi normal.")

# 3. Uji Friedman untuk tiga metode berpasangan
print("\n\n2. UJI FRIEDMAN")
print("-" * 60)

statistik, p_value = friedmanchisquare(
    data[metode[0]],
    data[metode[1]],
    data[metode[2]]
)

n = len(data)
k = len(metode)
kendall_w = statistik / (n * (k - 1))

print(f"Statistik Friedman : {statistik:.4f}")
print(f"P-value            : {p_value:.10f}")
print(f"Kendall's W        : {kendall_w:.4f}")

if p_value < 0.05:
    print("Kesimpulan: Terdapat perbedaan waktu eksekusi yang signifikan.")
else:
    print("Kesimpulan: Tidak ditemukan perbedaan yang signifikan.")

# 4. Uji lanjut Wilcoxon untuk setiap pasangan
print("\n\n3. UJI LANJUT WILCOXON")
print("-" * 60)

hasil = []

for a, b in combinations(metode, 2):
    statistik_w, p = wilcoxon(
        data[a],
        data[b],
        alternative="two-sided"
    )

    hasil.append({
        "Perbandingan": f"{nama_metode[a]} vs {nama_metode[b]}",
        "Statistik Wilcoxon": statistik_w,
        "P-value": p
    })

# Koreksi Holm untuk tiga perbandingan
hasil_df = pd.DataFrame(hasil)
p_values = hasil_df["P-value"].to_numpy()

urutan = np.argsort(p_values)
p_holm = np.empty(len(p_values))
running_max = 0

for rank, index in enumerate(urutan):
    nilai = min(1, (len(p_values) - rank) * p_values[index])
    running_max = max(running_max, nilai)
    p_holm[index] = running_max

hasil_df["P-value Holm"] = p_holm
hasil_df["Signifikan"] = hasil_df["P-value Holm"] < 0.05

print(hasil_df.to_string(index=False))

# 5. Ringkasan hasil
print("\n\n4. RINGKASAN")
print("-" * 60)
print("Jumlah percobaan:", n)
print("Jumlah metode:", k)
print("Taraf signifikansi: 0.05")
print("Metode pengujian utama: Friedman")
print("Metode pengujian lanjut: Wilcoxon dengan koreksi Holm")

# 6. Menyimpan hasil
hasil_df.to_csv("hasil_uji_wilcoxon.csv", index=False)

ringkasan = pd.DataFrame([{
    "Jumlah Percobaan": n,
    "Statistik Friedman": statistik,
    "P-value Friedman": p_value,
    "Kendall W": kendall_w
}])

ringkasan.to_csv("hasil_uji_friedman.csv", index=False)

print("\nFile hasil berhasil disimpan:")
print("- hasil_uji_friedman.csv")
print("- hasil_uji_wilcoxon.csv")
