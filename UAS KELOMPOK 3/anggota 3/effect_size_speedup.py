
from pathlib import Path
import pandas as pd
from scipy.stats import friedmanchisquare

# 1. Lokasi folder anggota 3
BASE_DIR = Path(__file__).resolve().parent

# 2. Membaca dataset benchmark anggota 1
FILE_DATA = BASE_DIR.parent / "anggota 1" / "data_benchmark_replikasi.csv"

df = pd.read_csv(FILE_DATA)

kolom = [
    "For_Loop_ms",
    "List_Comprehension_ms",
    "NumPy_Vectorized_ms"
]

# 3. Validasi dataset
if df[kolom].isnull().any().any():
    raise ValueError("Dataset mengandung nilai kosong.")

if (df[kolom] <= 0).any().any():
    raise ValueError("Waktu eksekusi harus lebih besar dari nol.")

# 4. Menghitung rata-rata waktu
rata_rata = df[kolom].mean()

# 5. Uji Friedman dan Kendall's W
n = len(df)
k = len(kolom)

hasil_friedman = friedmanchisquare(
    df[kolom[0]],
    df[kolom[1]],
    df[kolom[2]]
)

kendall_w = hasil_friedman.statistic / (n * (k - 1))

# 6. Menghitung speedup dan penghematan waktu
pasangan = [
    ("For-Loop vs List Comprehension", kolom[0], kolom[1]),
    ("For-Loop vs NumPy", kolom[0], kolom[2]),
    ("List Comprehension vs NumPy", kolom[1], kolom[2])
]

hasil = []

for nama, metode_lambat, metode_cepat in pasangan:
    speedup = (
        rata_rata[metode_lambat] /
        rata_rata[metode_cepat]
    )

    penghematan = (
        (rata_rata[metode_lambat] -
         rata_rata[metode_cepat]) /
        rata_rata[metode_lambat]
    ) * 100

    hasil.append({
        "Perbandingan": nama,
        "Speedup": speedup,
        "Penghematan Waktu (%)": penghematan
    })

speedup_df = pd.DataFrame(hasil)

# 7. Menampilkan hasil
print("=== RATA-RATA WAKTU EKSEKUSI ===")
print(rata_rata)

print("\n=== HASIL FRIEDMAN ===")
print(f"Statistik Friedman : {hasil_friedman.statistic:.4f}")
print(f"P-value             : {hasil_friedman.pvalue:.10f}")
print(f"Kendall's W         : {kendall_w:.4f}")

print("\n=== HASIL SPEEDUP ===")
print(speedup_df.to_string(index=False))

# 8. Menyimpan hasil
speedup_df.to_csv(
    BASE_DIR / "hasil_speedup.csv",
    index=False
)

print("\nHasil berhasil disimpan ke hasil_speedup.csv")
