import pandas as pd
from pathlib import Path

# Lokasi folder project
folder = Path(__file__).resolve().parent

# Membaca Excel dari dosen
file_excel = folder / "Topik03_Numerik_Python_Data_Mahasiswa.xlsx"

df = pd.read_excel(
    file_excel,
    sheet_name="Data_Mentah"
)

# Memeriksa nama kolom
kolom_wajib = [
    "Run",
    "For_Loop_ms",
    "List_Comprehension_ms",
    "NumPy_Vectorized_ms"
]

assert list(df.columns) == kolom_wajib, "Nama kolom tidak sesuai!"
assert len(df) == 30, "Jumlah pengujian bukan 30!"
assert not df.isnull().any().any(), "Ada data kosong!"

# Menyimpan dataset ke CSV
file_csv = folder / "data_mentah_topik03.csv"

df.to_csv(file_csv, index=False)

print("DATA BERHASIL DIPERIKSA")
print("Jumlah pengujian:", len(df))
print("Jumlah metode: 3")
print("Jumlah pengukuran:", len(df) * 3)
print("File CSV:", file_csv)
print("\nPreview data:")
print(df.head())