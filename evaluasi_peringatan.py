"""
evaluasi_peringatan.py
======================
Seberapa andal STATUS peringatan yang tampil di dashboard?

Status dashboard = peluang hujan TERTINGGI dalam J jam ke depan (J = JENDELA_PERINGATAN_JAM).
Karena itu keandalannya harus dihitung dengan aturan yang sama, bukan per jam:

  Untuk setiap jam asal t pada data uji:
    peluang_maks = max(peluang hujan pada t+1 .. t+J)           -> dasar status
    kejadian     = ada jam dengan curah hujan >= ambang dalam t+1 .. t+J

  Presisi = dari semua saat peringatan menyala, berapa yang benar-benar diikuti hujan
  Recall  = dari semua saat yang diikuti hujan, berapa yang didahului peringatan

Dijalankan otomatis di akhir latih_final.py, atau manual:
    python evaluasi_peringatan.py
"""

import contextlib
import io

import numpy as np
import pandas as pd
import xgboost as xgb

import fitur
import konfig
import prakiraan

AMBANG_PELUANG = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]


def main():
    model = prakiraan.muat_model()
    meta = model["meta"]
    J = konfig.JENDELA_PERINGATAN_JAM
    ambang_mm = meta["ambang_hujan_mm"]

    with contextlib.redirect_stdout(io.StringIO()):
        d = fitur.siapkan_data(horizon=J, skalakan=False)
        df, variabel = fitur.muat_data()
    W, n_var = fitur.WINDOW, len(variabel)

    # Jam asal t untuk tiap sampel uji (sampel uji horizon J: jam target = asal + J)
    b = len(d["y_latih"]) + len(d["y_val"])
    n_uji = len(d["y_uji"])
    awal = W - 1 + J
    pos_asal = np.arange(awal + b, awal + b + n_uji) - J
    waktu_asal = df["datetime"].iloc[pos_asal].reset_index(drop=True)
    jendela = d["X_tab_uji"][:, : W * n_var]            # bagian riwayat, sama untuk semua horizon

    def fitur_waktu(h):
        t = waktu_asal + pd.Timedelta(hours=h)
        jam, bulan = t.dt.hour.to_numpy(), t.dt.month.to_numpy()
        return np.column_stack([np.sin(2 * np.pi * jam / 24), np.cos(2 * np.pi * jam / 24),
                                np.sin(2 * np.pi * bulan / 12), np.cos(2 * np.pi * bulan / 12)])

    # Pemeriksaan: fitur waktu rekonstruksi harus identik dengan fitur pelatihan pada horizon J
    assert np.allclose(fitur_waktu(J), d["X_tab_uji"][:, W * n_var:], atol=1e-9), "Fitur waktu tidak cocok"

    P = np.zeros((n_uji, J))
    for h in range(1, J + 1):
        p = model["clf"][h].predict(xgb.DMatrix(np.hstack([jendela, fitur_waktu(h)])))
        kal = model["kalibrasi"].get(h)
        if kal:
            p = np.interp(p, kal["x"], kal["y"])
        P[:, h - 1] = p
    peluang_maks = P.max(axis=1)

    hujan = df["curah_hujan"].to_numpy()
    kejadian = np.array([hujan[i + 1: i + J + 1].max() >= ambang_mm for i in pos_asal])
    dasar = float(kejadian.mean())

    baris = []
    for amb in AMBANG_PELUANG:
        nyala = peluang_maks >= amb
        tp = int((nyala & kejadian).sum())
        baris.append({
            "Jendela_jam": J, "Ambang_peluang": amb, "N_asal": n_uji,
            "N_peringatan": int(nyala.sum()), "Persen_waktu_peringatan": float(nyala.mean()),
            "Presisi": tp / nyala.sum() if nyala.sum() else np.nan,
            "Recall": tp / kejadian.sum() if kejadian.sum() else np.nan,
            "Laju_hujan_dasar": dasar, "N_kejadian": int(kejadian.sum()),
        })
    hasil = pd.DataFrame(baris)
    hasil.to_csv(f"{konfig.FOLDER_HASIL}/final_peringatan_kebijakan.csv", index=False, encoding="utf-8")

    print(f"\nKEBIJAKAN PERINGATAN: peluang tertinggi dalam {J} jam ke depan "
          f"(hujan >= {ambang_mm:g} mm/jam)")
    print(f"Data uji: {n_uji:,} jam asal | jam yang diikuti hujan dalam {J} jam: "
          f"{kejadian.sum()} ({dasar * 100:.1f}%)")
    tampil = hasil[["Ambang_peluang", "N_peringatan", "Persen_waktu_peringatan", "Presisi", "Recall"]].copy()
    print(tampil.round(3).to_string(index=False))
    print(f"[OK] Tersimpan: {konfig.FOLDER_HASIL}/final_peringatan_kebijakan.csv")


if __name__ == "__main__":
    main()
