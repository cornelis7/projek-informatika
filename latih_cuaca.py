"""
latih_cuaca.py
==============
Melatih model KONDISI CUACA (cerah, berawan, gerimis, hujan ringan, hujan sedang-lebat),
satu model per jam ke depan. Fiturnya sama persis dengan latih_final.py.

Cara pakai (setelah latih_final.py):
    python latih_cuaca.py
    python latih_cuaca.py --cepat

Hasil:
  models/final/cuaca_h*.ubj
  results/final_cuaca_evaluasi.csv
"""

import argparse
import contextlib
import io
import os

import numpy as np
import pandas as pd
import xgboost as xgb

import cuaca
import fitur
import konfig


def main(horizon_maks=konfig.HORIZON_MAKS, cepat=False):
    os.makedirs(konfig.FOLDER_MODEL, exist_ok=True)
    os.makedirs(konfig.FOLDER_HASIL, exist_ok=True)
    df, _ = fitur.muat_data()
    hujan = df["curah_hujan"].to_numpy()
    awan = df["tutupan_awan"].to_numpy()
    label = cuaca.beri_label(hujan, awan)
    hasil = []

    for h in range(1, horizon_maks + 1):
        with contextlib.redirect_stdout(io.StringIO()):
            d = fitur.siapkan_data(horizon=h, skalakan=False)
        # baris data yang menjadi target tiap sampel, lalu dibagi latih / validasi / uji
        awal = fitur.WINDOW - 1 + h
        n_lat, n_val, n_uji = len(d["y_latih"]), len(d["y_val"]), len(d["y_uji"])
        y = label[awal: awal + n_lat + n_val + n_uji]
        y_lat, y_val, y_uji = np.split(y, [n_lat, n_lat + n_val])

        m = xgb.XGBClassifier(objective="multi:softprob", max_depth=4, subsample=0.8,
                              colsample_bytree=0.8, tree_method="hist", random_state=42,
                              n_jobs=-1, eval_metric="mlogloss",
                              n_estimators=150 if cepat else 600,
                              learning_rate=0.1 if cepat else 0.05,
                              early_stopping_rounds=20)
        m.fit(d["X_tab_latih"], y_lat, eval_set=[(d["X_tab_val"], y_val)], verbose=False)
        # simpan sampai pohon terbaik saja, supaya prediksi di aplikasi sama dengan saat evaluasi
        m.get_booster()[: m.best_iteration + 1].save_model(f"{konfig.FOLDER_MODEL}/cuaca_h{h}.ubj")

        p = m.predict_proba(d["X_tab_uji"])
        tebak = p.argmax(axis=1)
        benar_satu = np.eye(len(cuaca.KELAS))[y_uji]
        dasar = np.bincount(y_lat, minlength=len(cuaca.KELAS)) / len(y_lat)
        brier = float(((p - benar_satu) ** 2).sum(axis=1).mean())
        brier_dasar = float(((dasar - benar_satu) ** 2).sum(axis=1).mean())
        baris = {"Horizon": h, "Akurasi": float((tebak == y_uji).mean()),
                 "Akurasi_tebak_kelas_terbanyak": float((y_uji == dasar.argmax()).mean()),
                 "BSS": 1 - brier / brier_dasar}
        for i, (kunci, _, _) in enumerate(cuaca.KELAS):
            baris[f"N_{kunci}"] = int((y_uji == i).sum())
            baris[f"Recall_{kunci}"] = float((tebak[y_uji == i] == i).mean()) if (y_uji == i).any() else np.nan
        hasil.append(baris)
        print(f"[OK] cuaca horizon {h:2d} jam | akurasi {baris['Akurasi']:.0%}", flush=True)

    pd.DataFrame(hasil).to_csv(f"{konfig.FOLDER_HASIL}/final_cuaca_evaluasi.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--horizon-maks", type=int, default=konfig.HORIZON_MAKS)
    p.add_argument("--cepat", action="store_true")
    a = p.parse_args()
    main(a.horizon_maks, a.cepat)
