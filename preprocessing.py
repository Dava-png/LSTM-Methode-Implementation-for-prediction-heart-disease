"""
preprocessing.py
Memisahkan data DUPLIKAT dari dataset penyakit jantung.

Aturan:
  - Baris dianggap DUPLIKAT jika seluruh kolomnya sama persis dengan baris lain.
  - Kemunculan pertama dipertahankan sebagai data unik.
  - Baris duplikat dibuang (tidak disimpan).

Output:
    data_bersih.csv -> data unik (tanpa duplikat), disimpan di folder yang sama.
  Kolom 'indeks_csv' menyimpan posisi baris asli (0-based) di CSV.
"""
import pandas as pd

CSV = 'heart_statlog_cleveland_hungary_final.csv'
OUT = 'data_bersih.csv'


def muat_data(path=CSV):
    """Membaca dataset mentah dari CSV."""
    return pd.read_csv(path)


def pisahkan_duplikat(df):
    """Mengembalikan (data_unik, data_duplikat).

    Duplikat = baris yang seluruh kolomnya sama dengan baris sebelumnya (keep='first').
    """
    mask_dup = df.duplicated(keep='first')
    data_unik = df.loc[~mask_dup].copy()
    data_duplikat = df.loc[mask_dup].copy()
    return data_unik, data_duplikat


if __name__ == '__main__':
    df = muat_data()
    print(f'Total baris   : {len(df)}')

    unik, duplikat = pisahkan_duplikat(df)
    print(f'Data unik     : {len(unik)}')
    print(f'Data duplikat : {len(duplikat)} (dibuang)')

    # sertakan posisi baris asli (0-based) agar mudah dilacak ke CSV
    unik.insert(0, 'indeks_csv', unik.index)

    unik.reset_index(drop=True).to_csv(OUT, index=False)
    print(f'Disimpan: {OUT}')
