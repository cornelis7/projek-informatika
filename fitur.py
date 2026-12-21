"""
fitur.py
========
Menyiapkan data yang SAMA untuk semua model (Linear Regression, XGBoost, LSTM).

Semua model memakai: variabel yang sama, jendela riwayat yang sama,
pembagian data yang sama, dan penskalaan yang sama. Itu yang membuat
perbandingannya adil.

Alur:
  CSV per jam -> skala -> potong jendela 24 jam -> tambah fitur waktu (sin/cos)
  -> bagi latih / validasi / uji (berurutan menurut waktu)
"""

import numpy as np
import pandas as pd

# ─── Konfigurasi ──────────────────────────────────────────────────────────────
CSV = "data/cuaca_semarang.csv"

# 6 variabel yang disetujui dosen. Yang belum ada di CSV dilewati dengan peringatan
# (jalankan ulang fetch_data.py supaya "tekanan" dan "tutupan_awan" ikut terambil).
VARIABEL = ["suhu", "kelembaban", "curah_hujan", "kec_angin", "tekanan", "tutupan_awan"]

# Yang DIPREDIKSI. Tekanan dan awan hanya menjadi input.
TARGET = ["suhu", "kelembaban", "curah_hujan", "kec_angin"]

WINDOW  = 24     # berapa jam ke belakang yang dilihat model
HORIZON = 3      # berapa jam ke depan yang diprediksi

TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15      # sisanya (0.15) untuk uji


# ─── 1. Baca data ─────────────────────────────────────────────────────────────
def muat_data(path=CSV):
    df = pd.read_csv(path, parse_dates=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)

    ada    = [v for v in VARIABEL if v in df.columns]
    hilang = [v for v in VARIABEL if v not in df.columns]
    if hilang:
        print(f"[PERINGATAN] Kolom belum ada di CSV, dilewati: {hilang}")
        print("             Jalankan ulang fetch_data.py untuk mengambilnya.")

    # Jendela 24 jam hanya masuk akal kalau jamnya berurutan tanpa celah
    selisih = df["datetime"].diff().dropna()
    assert (selisih == pd.Timedelta(hours=1)).all(), "Ada jam yang hilang atau ganda!"
    return df, ada


# ─── 2. Siapkan semuanya ──────────────────────────────────────────────────────
def siapkan_data(path=CSV, tanpa_tekanan_awan=False, waktu="sincos", horizon=HORIZON, skalakan=True):
    """
    tanpa_tekanan_awan : True -> buang tekanan & awan (untuk eksperimen "dengan vs tanpa")
    waktu              : "sincos" (jam & bulan sebagai sin/cos) atau "mentah" (angka jam & bulan apa adanya)
    horizon            : berapa jam ke depan yang diprediksi
    skalakan           : False -> pakai nilai asli (untuk model pohon seperti XGBoost, yang tidak butuh skala)
    """
    df, variabel = muat_data(path)
    if tanpa_tekanan_awan:
        variabel = [v for v in variabel if v not in ("tekanan", "tutupan_awan")]
    n_baris = len(df)
    n_var   = len(variabel)
    idx_target = [variabel.index(t) for t in TARGET]

    # Jumlah sampel: tiap sampel = 24 jam riwayat + 1 nilai yang diprediksi 3 jam setelahnya
    n = n_baris - WINDOW - horizon + 1
    a = int(n * TRAIN_FRAC)                  # sampel latih: [0, a)
    b = int(n * (TRAIN_FRAC + VAL_FRAC))     # sampel validasi: [a, b), uji: [b, n)

    # --- Penskalaan: rata-rata & simpangan baku dihitung dari DATA LATIH saja ---
    # (kalau dihitung dari seluruh data, informasi data uji "bocor" ke model)
    baris_latih_akhir = a + WINDOW + horizon - 1
    nilai = df[variabel].to_numpy(dtype=float)
    if skalakan:
        mean = nilai[:baris_latih_akhir].mean(axis=0)
        std  = nilai[:baris_latih_akhir].std(axis=0)
        std[std == 0] = 1.0
    else:
        mean, std = np.zeros(n_var), np.ones(n_var)
    skala = (nilai - mean) / std

    # --- Potong jendela: sampel i memakai jam i .. i+23 ---
    jendela = np.lib.stride_tricks.sliding_window_view(skala, WINDOW, axis=0)  # (.., F, W)
    X_seq = jendela.transpose(0, 2, 1)[:n]                                    # (n, 24, F)

    # --- Nilai yang diprediksi: 3 jam setelah jam terakhir di jendela ---
    awal = WINDOW - 1 + horizon
    y = skala[awal: awal + n][:, idx_target]                                  # (n, 4)
    hujan_raw = nilai[awal: awal + n, variabel.index("curah_hujan")]            # mm/jam asli, untuk label hujan

    # --- Fitur waktu (sin/cos) untuk jam yang DIPREDIKSI ---
    jam_target = df["datetime"].iloc[awal: awal + n]
    jam, bulan = jam_target.dt.hour.to_numpy(), jam_target.dt.month.to_numpy()
    if waktu == "sincos":
        X_waktu = np.column_stack([
            np.sin(2 * np.pi * jam / 24),  np.cos(2 * np.pi * jam / 24),
            np.sin(2 * np.pi * bulan / 12), np.cos(2 * np.pi * bulan / 12),
        ])
    elif waktu == "mentah":
        # pembanding: jam & bulan sebagai angka biasa (jam 23 dan 0 tampak berjauhan)
        X_waktu = np.column_stack([jam / 23, (bulan - 1) / 11])
    else:
        raise ValueError("waktu harus 'sincos' atau 'mentah'")

    # --- Dua "bentuk" input dengan isi informasi yang sama ---
    # a) tabular (Linear & XGBoost): 24 jam x F variabel diratakan jadi kolom + 4 fitur waktu
    X_tab = np.hstack([X_seq.reshape(n, -1), X_waktu])
    # b) urutan (LSTM): tiap langkah jam membawa F variabel + 4 fitur waktu
    waktu_ulang = np.repeat(X_waktu[:, None, :], WINDOW, axis=1)
    X_lstm = np.concatenate([X_seq, waktu_ulang], axis=2)

    # --- Pembanding naif: tebakan = nilai terakhir yang teramati ---
    naif = X_seq[:, -1, :][:, idx_target]

    sl = {"latih": slice(0, a), "val": slice(a, b), "uji": slice(b, n)}
    d = {
        "variabel": variabel, "target": TARGET,
        "mean_target": mean[idx_target], "std_target": std[idx_target],
        "n_fitur_tabular": X_tab.shape[1],
        "horizon": horizon, "waktu": waktu,
    }
    for nama, s in sl.items():
        d[f"X_tab_{nama}"]  = X_tab[s]
        d[f"X_lstm_{nama}"] = X_lstm[s]
        d[f"y_{nama}"]      = y[s]
        d[f"y_hujan_{nama}"] = hujan_raw[s]
    d["naif_uji"] = naif[sl["uji"]]
    d["periode_uji"] = (str(df["datetime"].iloc[awal + b]), str(df["datetime"].iloc[awal + n - 1]))

    print(f"[INFO] Variabel ({n_var}): {variabel}")
    print(f"[INFO] Jendela {WINDOW} jam, prediksi {horizon} jam ke depan | waktu: {waktu}")
    print(f"[INFO] Fitur tabular: {X_tab.shape[1]} | bentuk LSTM: {X_lstm.shape[1:]}")
    print(f"[INFO] Sampel -> latih {a} | val {b - a} | uji {n - b}")
    return d


# ─── 3. Metrik (dalam satuan ASLI, bukan skala) ───────────────────────────────
def _asli(y, d):
    return y * d["std_target"] + d["mean_target"]


def hitung_metrik(y_benar, y_prediksi, d):
    """MAE, RMSE, dan R2 per target, dalam satuan asli."""
    benar, pred = _asli(y_benar, d), _asli(y_prediksi, d)
    hasil = {}
    for i, t in enumerate(d["target"]):
        galat = pred[:, i] - benar[:, i]
        ss_res = float(np.sum(galat ** 2))
        ss_tot = float(np.sum((benar[:, i] - benar[:, i].mean()) ** 2))
        hasil[t] = {"MAE": float(np.mean(np.abs(galat))),
                    "RMSE": float(np.sqrt(np.mean(galat ** 2))),
                    "R2": 1 - ss_res / ss_tot}
    return hasil


def hitung_kejadian_hujan(y_benar, y_prediksi, d, ambang_list):
    """Seberapa baik model mendeteksi jam hujan >= ambang (mm/jam)?
    Presisi = dari semua peringatan, berapa yang benar.
    Recall  = dari semua kejadian hujan nyata, berapa yang terdeteksi."""
    i = d["target"].index("curah_hujan")
    benar, pred = _asli(y_benar, d)[:, i], _asli(y_prediksi, d)[:, i]
    hasil = {}
    for ambang in ambang_list:
        b, p = benar >= ambang, pred >= ambang
        tp, fp, fn = int((b & p).sum()), int((~b & p).sum()), int((b & ~p).sum())
        presisi = tp / (tp + fp) if (tp + fp) else float("nan")
        recall  = tp / (tp + fn) if (tp + fn) else float("nan")
        f1 = (2 * presisi * recall / (presisi + recall)
              if (presisi == presisi and recall == recall and presisi + recall > 0) else float("nan"))
        hasil[ambang] = {"Presisi": presisi, "Recall": recall, "F1": f1, "N_kejadian": int(b.sum())}
    return hasil
