import pandas as pd

FILE_CSV = "Seberapa Berpengaruh Canva Membantu Mahasiswa Teknik UNTIRTA dalam Mengerjakan Tugas Presentasi .csv"

raw = pd.read_csv(FILE_CSV)
df = raw.iloc[:, :17].copy()
df.columns = [
    "timestamp", "is_ft_untirta", "jurusan", "angkatan", "frekuensi_canva",
    "X1_1", "X1_2", "X1_3",
    "X2_1", "X2_2", "X2_3",
    "X3_1", "X3_2", "X3_3",
    "Y_1",  "Y_2", "Y_3_duplikat"
]

likert = ["X1_1", "X1_2", "X1_3", "X2_1", "X2_2", "X2_3",
          "X3_1", "X3_2", "X3_3", "Y_1", "Y_2", "Y_3_duplikat"]
df[likert] = df[likert].apply(pd.to_numeric, errors="coerce")

mask_ft = df["is_ft_untirta"].astype(str).str.strip().str.lower().isin(["ya", "iya", "yes"])
mask_pakai = ~df["frekuensi_canva"].astype(str).str.strip().str.lower().str.contains("tidak pernah")

print("Total mentah       :", len(df))
print("Non-FT UNTIRTA     :", int((~mask_ft).sum()))
print("Tidak pernah Canva :", int((mask_ft & ~mask_pakai).sum()))

df = df[mask_ft & mask_pakai].dropna(subset=likert[:-1]).copy()
df = df.drop(columns=["Y_3_duplikat"]).reset_index(drop=True)

# Skor komposit rata-rata (skala 1-5)
df["X1"] = df[["X1_1", "X1_2", "X1_3"]].mean(axis=1)
df["X2"] = df[["X2_1", "X2_2", "X2_3"]].mean(axis=1)
df["X3"] = df[["X3_2", "X3_3"]].mean(axis=1)
df["Y"]  = df[["Y_1", "Y_2"]].mean(axis=1)

df.to_csv("data_bersih.csv", index=False)
print(f"Selesai! Sampel bersih: {len(df)} -> data_bersih.csv")