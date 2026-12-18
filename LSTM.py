"""
LSTM, mengikuti langkah-langkah di file Excel.

Kenapa tanpa BPTT?
  Tiap pasien (satu baris data) dianggap 1 langkah waktu (timesteps = 1), dengan h0 = 0 dan c0 = 0.
  Tidak ada urutan waktu yang dibuka (unroll), jadi gradien tidak merambat antar waktu.
  Pelatihannya sama dengan backpropagation biasa.

Pemetaan ke Excel (sheet LSTM_Manual):
  Excel bagian 1 -> hitung_parameter_normalisasi()   Min, Max, Median pengganti nilai 0
  Excel bagian 2 -> parameter_acak()                 Bobot awal acak W, U, b, wd, bd
  Excel bagian 4 -> praproses()                       Data ternormalisasi (x)
  Excel bagian 5 -> forward_lstm()                    z, f, i, g, o, c, h, p, prediksi
  Excel bagian 6 -> ringkasan() / cetak_ringkasan()   Jumlah sampel, kelas aktual & prediksi, TP, TN, FP, FN, Akurasi, Presisi, Recall, F1-score
  (Perhitungan manual per sampel tidak lagi digenerate di sini; ada di file Excel.)

Kebutuhan : python, numpy, pandas, scikit-learn.
Jalankan  : python LSTM.py
"""
import os, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
CSV = 'data_bersih.csv'
OUT = 'hasil_lstm'
os.makedirs(OUT, exist_ok=True)

NUM = ['age', 'resting bp s', 'cholesterol', 'max heart rate', 'oldpeak']   # numerik -> min-max
BIN = ['sex', 'fasting blood sugar', 'exercise angina']                      # biner   -> apa adanya
NOM = {'chest pain type': [1, 2, 3, 4],                                      # nominal -> one-hot
       'resting ecg': [0, 1, 2],
       'ST slope': [0, 1, 2, 3]}
NAMA_FITUR = NUM + BIN + [f'{c}={v}' for c, vs in NOM.items() for v in vs]   # 19 fitur
GATES = ['f', 'i', 'g', 'o']          # urutan baris bobot di Excel: Wf, Wi, Wg, Wo


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# =====================================================================================
# EXCEL BAGIAN 1: PARAMETER NORMALISASI (Min, Max, Median pengganti nilai 0)
# =====================================================================================
def hitung_parameter_normalisasi(df_fit):
    """Dihitung dari baris yang diberikan.
    - Excel milik Anda (bobot PPT) : dari seluruh data final.
    - Excel bobot terlatih         : dari DATA LATIH saja (agar tidak ada kebocoran data)."""
    # Nilai 0 pada cholesterol & resting bp s dianggap data hilang -> diganti median nilai non-nol
    median = {c: float(df_fit.loc[df_fit[c] != 0, c].median()) for c in ['resting bp s', 'cholesterol']}
    d = df_fit.copy()
    for c, m in median.items():
        d.loc[d[c] == 0, c] = m
    # Min dan Max dihitung SETELAH imputasi (sama dengan baris "Min" dan "Max" di Excel)
    return {'median': median,
            'min': {c: float(d[c].min()) for c in NUM},
            'max': {c: float(d[c].max()) for c in NUM}}


# =====================================================================================
# EXCEL BAGIAN 4: DATA TERNORMALISASI (x)
# =====================================================================================
def praproses(df_mentah, pn):
    """Mengubah data mentah (Excel bagian 3) menjadi x (Excel bagian 4), 19 kolom."""
    d = df_mentah.copy()
    kolom = {}
    for c in NUM:
        v = d[c].astype(float)
        if c in pn['median']:                          # =IF(nilai=0, median, nilai)
            v = v.where(v != 0, pn['median'][c])
        kolom[c] = (v - pn['min'][c]) / (pn['max'][c] - pn['min'][c])    # =(nilai-min)/(max-min)
    for c in BIN:
        kolom[c] = d[c].astype(float)                  # biner dipakai apa adanya
    for c, vs in NOM.items():
        for v in vs:
            kolom[f'{c}={v}'] = (d[c] == v).astype(float)                 # =IF(nilai=k,1,0)  (one-hot)
    return pd.DataFrame(kolom, index=d.index)[NAMA_FITUR]


# =====================================================================================
# EXCEL BAGIAN 2: BOBOT
# =====================================================================================
def parameter_acak(rng):
    """Bobot awal untuk pelatihan: W acak kecil (Glorot), U dan bias 0, bias forget 1."""
    n = len(NAMA_FITUR)
    batas = np.sqrt(6.0 / (n + 1))
    return {'W': {g: rng.uniform(-batas, batas, n) for g in GATES},
            'U': {g: 0.0 for g in GATES},
            'b': {g: (1.0 if g == 'f' else 0.0) for g in GATES},
            'wd': float(rng.uniform(-1, 1)), 'bd': 0.0}


# =====================================================================================
# EXCEL BAGIAN 5: PERHITUNGAN LSTM (forward pass, 1 langkah waktu)
# =====================================================================================
def forward_lstm(X, P, h0=0.0, c0=0.0):
    """X: array (n, 19). Setiap langkah di bawah = satu kolom di sheet Excel bagian 5."""
    # Kolom z_f, z_i, z_g, z_o   -> =SUMPRODUCT(x, W) + U*h0 + b
    z = {g: X @ P['W'][g] + P['U'][g] * h0 + P['b'][g] for g in GATES}
    # Kolom f, i, o (sigmoid) dan g (tanh)
    f = sigmoid(z['f'])            # forget gate : =1/(1+EXP(-z_f))
    i = sigmoid(z['i'])            # input gate  : =1/(1+EXP(-z_i))
    g = np.tanh(z['g'])            # candidate   : =TANH(z_g)
    o = sigmoid(z['o'])            # output gate : =1/(1+EXP(-z_o))
    # Kolom c : cell state = memori lama yang dipertahankan + informasi baru
    c = f * c0 + i * g             # =f*c0 + i*g
    # Kolom h : hidden state
    tc = np.tanh(c)
    h = o * tc                     # =o*TANH(c)
    # Kolom p : lapisan Dense (probabilitas penyakit jantung)
    p = sigmoid(P['wd'] * h + P['bd'])    # =1/(1+EXP(-(wd*h+bd)))
    return {'z_f': z['f'], 'z_i': z['i'], 'z_g': z['g'], 'z_o': z['o'],
            'f': f, 'i': i, 'g': g, 'o': o, 'c': c, 'tc': tc, 'h': h, 'p': p}


# =====================================================================================
# EXCEL BAGIAN 6: RINGKASAN EVALUASI
# =====================================================================================
def ringkasan(y, pred):
    """Mengembalikan 13 baris yang sama persis dengan bagian 6 (Ringkasan) di Excel, urutannya juga sama."""
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    pres = tp / (tp + fp) if tp + fp else 0.0              # =IF(TP+FP=0,0,TP/(TP+FP))
    rec = tp / (tp + fn) if tp + fn else 0.0               # =IF(TP+FN=0,0,TP/(TP+FN))
    f1 = 2 * pres * rec / (pres + rec) if pres + rec else 0.0
    return {'Jumlah sampel': len(y),                       # =COUNT(...)
            'Aktual kelas 1 (sakit)': int((y == 1).sum()),     # =COUNTIF(Aktual,1)
            'Aktual kelas 0 (normal)': int((y == 0).sum()),    # =COUNTIF(Aktual,0)
            'Prediksi kelas 1': int((pred == 1).sum()),        # =COUNTIF(Prediksi,1)
            'Prediksi kelas 0': int((pred == 0).sum()),        # =COUNTIF(Prediksi,0)
            'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn,
            'Akurasi': (tp + tn) / len(y),                     # =(TP+TN)/Jumlah sampel
            'Presisi': pres, 'Recall': rec, 'F1-score': f1}

def cetak_ringkasan(judul, y, pred):
    """Mencetak ringkasan seperti tabel di Excel (dua kolom: nama, nilai). Metrik ditampilkan sebagai persen."""
    r = ringkasan(y, pred)
    print(f'\n--- Ringkasan evaluasi: {judul} ---')
    for nama, nilai in r.items():
        teks = f'{nilai * 100:.2f}%' if nama in ('Akurasi', 'Presisi', 'Recall', 'F1-score') else str(nilai)
        print(f'{nama:<26}{teks:>10}')
    return r


def hitung_data(sampel, P, pn, ambang, judul, nama_file):
    """Menghitung seluruh data pada Excel (bobot terlatih) lalu menyimpan ke CSV."""
    X = praproses(sampel.drop(columns='target'), pn).values               # Excel bagian 4
    r = forward_lstm(X, P)                                                 # Excel bagian 5
    pred = (r['p'] >= ambang).astype(int)                                  # kolom Prediksi
    y = sampel['target'].values                                            # kolom Aktual
    tabel = pd.DataFrame({'indeks_csv': sampel.index, 'z_f': r['z_f'], 'z_i': r['z_i'], 'z_g': r['z_g'],
                          'z_o': r['z_o'], 'f': r['f'], 'i': r['i'], 'g': r['g'], 'o': r['o'], 'c': r['c'],
                          'h': r['h'], 'p': r['p'], 'prediksi': pred, 'aktual': y, 'benar': (pred == y).astype(int)})
    tabel.insert(0, 'No', range(1, len(tabel) + 1))
    tabel.to_csv(f'{OUT}/{nama_file}', index=False)

    print(f'\n===== {judul} =====')
    print(tabel[['No', 'indeks_csv', 'z_f', 'c', 'h', 'p', 'prediksi', 'aktual', 'benar']].round(6).to_string(index=False))
    cetak_ringkasan(judul, y, pred)                                        # Excel bagian 6
    return tabel


# =====================================================================================
# PELATIHAN (backpropagation biasa, karena timesteps = 1 dan h0 = c0 = 0)
# =====================================================================================
def gradien(X, y, P):
    """Gradien loss binary cross-entropy terhadap tiap parameter.
    Dengan h0 = c0 = 0:
      - f dikalikan c0 (=0)    -> Wf, bf tidak memengaruhi loss (gradien 0, tidak berubah)
      - U dikalikan h0 (=0)    -> U tidak memengaruhi loss (gradien 0, tidak berubah)
    Maka yang dilatih: Wi, Wg, Wo, bi, bg, bo, wd, bd."""
    n = len(y)
    r = forward_lstm(X, P)
    dlogit = (r['p'] - y) / n                       # turunan loss terhadap (wd*h + bd)
    G = {'W': {g: np.zeros(X.shape[1]) for g in GATES}, 'b': {g: 0.0 for g in GATES}}
    G['wd'] = float(np.sum(dlogit * r['h']))
    G['bd'] = float(np.sum(dlogit))
    dh = dlogit * P['wd']
    d_zo = dh * r['tc'] * r['o'] * (1 - r['o'])     # lewat o = sigmoid(z_o)
    dc = dh * r['o'] * (1 - r['tc'] ** 2)           # lewat tanh(c)
    d_zi = dc * r['g'] * r['i'] * (1 - r['i'])      # lewat i = sigmoid(z_i)
    d_zg = dc * r['i'] * (1 - r['g'] ** 2)          # lewat g = tanh(z_g)
    for gate, dz in (('o', d_zo), ('i', d_zi), ('g', d_zg)):
        G['W'][gate] = X.T @ dz
        G['b'][gate] = float(dz.sum())
    return G

def loss_bce(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def latih(Xtr, ytr, Xva, yva, rng, lr=0.01, epochs=300, batch=32, sabar=15):
    """Optimizer Adam. Berhenti otomatis jika loss validasi tidak membaik (early stopping)."""
    P = parameter_acak(rng)
    kunci = [('W', g) for g in 'igo'] + [('b', g) for g in 'igo'] + [('wd',), ('bd',)]

    def ambil(D, k): return D[k[0]][k[1]] if len(k) == 2 else D[k[0]]
    def simpan(D, k, v):
        if len(k) == 2: D[k[0]][k[1]] = v
        else: D[k[0]] = v

    m = {k: 0.0 for k in kunci}; v = {k: 0.0 for k in kunci}; t = 0
    terbaik, loss_terbaik, tunggu = None, np.inf, 0
    for ep in range(1, epochs + 1):
        urut = rng.permutation(len(ytr))
        for s in range(0, len(urut), batch):
            ib = urut[s:s + batch]
            G = gradien(Xtr[ib], ytr[ib], P); t += 1
            for k in kunci:
                g_ = ambil(G, k)
                m[k] = 0.9 * m[k] + 0.1 * g_
                v[k] = 0.999 * v[k] + 0.001 * g_ ** 2
                mh = m[k] / (1 - 0.9 ** t); vh = v[k] / (1 - 0.999 ** t)
                # bobot_baru = bobot_lama - learning_rate * gradien (versi Adam)
                simpan(P, k, ambil(P, k) - lr * mh / (np.sqrt(vh) + 1e-8))
        lv = loss_bce(yva, forward_lstm(Xva, P)['p'])
        if lv < loss_terbaik - 1e-6:
            loss_terbaik, tunggu = lv, 0
            terbaik = {'W': {g: P['W'][g].copy() for g in GATES}, 'U': dict(P['U']), 'b': dict(P['b']),
                       'wd': P['wd'], 'bd': P['bd']}
        else:
            tunggu += 1
            if tunggu >= sabar: break
    info = {'total_epoch': ep, 'maks_epoch': epochs, 'total_iterasi': t,
            'total_sampel': len(ytr), 'batch': batch}
    print(f'Pelatihan berhenti di epoch {ep} (dari maksimal {epochs}), '
          f'total iterasi mini-batch = {t}, loss validasi terbaik = {loss_terbaik:.4f}')
    return terbaik, info


# =====================================================================================
# PROGRAM UTAMA
# =====================================================================================
if __name__ == '__main__':
    df = pd.read_csv(CSV)
    sampel = df.sample(n=len(df), random_state=SEED)       # seluruh data (untuk CSV bobot terlatih)

    # ---------- B. PELATIHAN TANPA BPTT ----------
    idx_tr, idx_te = train_test_split(df.index, test_size=0.2, stratify=df['target'], random_state=SEED)
    pn_tr = hitung_parameter_normalisasi(df.loc[idx_tr])     # Min/Max HANYA dari data latih
    X_all = praproses(df.drop(columns='target'), pn_tr)
    y_all = df['target'].values.astype(float)
    # sisihkan 20% data latih sebagai validasi untuk early stopping
    idx_fit, idx_val = train_test_split(idx_tr, test_size=0.2, stratify=df.loc[idx_tr, 'target'], random_state=SEED)
    rng = np.random.default_rng(SEED)
    P, info_latih = latih(X_all.loc[idx_fit].values, y_all[idx_fit], X_all.loc[idx_val].values, y_all[idx_val], rng)

    # ---------- C. EVALUASI PADA DATA UJI (hasil utama untuk perbandingan algoritma) ----------
    p_uji = forward_lstm(X_all.loc[idx_te].values, P)['p']
    print('\n===== C. EVALUASI DATA UJI (%d baris) =====' % len(idx_te))
    cetak_ringkasan('C. Data uji', y_all[idx_te], (p_uji >= 0.5).astype(int))

    # ---------- D. HITUNG DATA DENGAN BOBOT TERLATIH -> CSV ----------
    hitung_data(sampel, P, pn_tr, 0.5,
                     'D. DATA, BOBOT TERLATIH', 'manual_bobot_terlatih.csv')

    print('\nBobot terlatih (bf, Wf, U tidak ikut berubah karena h0 = c0 = 0):')
    print('  b  :', {g: round(float(P['b'][g]), 4) for g in GATES}, ' wd =', round(float(P['wd']), 4), ' bd =', round(float(P['bd']), 4))

    # Simpan bobot terlatih (format sama dengan parameter_lstm.json) agar bisa dipindahkan ke sheet Parameter Excel
    simpan = {'features': NAMA_FITUR, 'medians': pn_tr['median'],
              'minmax': {c: [pn_tr['min'][c], pn_tr['max'][c]] for c in NUM},
              'W': {g: P['W'][g].tolist() for g in GATES}, 'U': {g: float(P['U'][g]) for g in GATES},
              'b': {g: float(P['b'][g]) for g in GATES}, 'wd': float(P['wd']), 'bd': float(P['bd'])}
    json.dump(simpan, open(f'{OUT}/parameter_lstm_numpy.json', 'w'), indent=2)
    print(f'Bobot disimpan di {OUT}/parameter_lstm_numpy.json')

    # ---------- TOTAL LOOPING PELATIHAN ----------
    print('\n===== TOTAL LOOPING PELATIHAN =====')
    print(f"Total epoch dijalankan : {info_latih['total_epoch']} dari maksimal {info_latih['maks_epoch']}")
    print(f"Total iterasi mini-batch: {info_latih['total_iterasi']} (= {info_latih['total_epoch']} epoch x "
          f"ceil({info_latih['total_sampel']}/{info_latih['batch']}) batch)")
    print(f"Total sampel latih     : {info_latih['total_sampel']} (batch = {info_latih['batch']})")