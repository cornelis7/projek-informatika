"""
latih_final.py
==============
Melatih model FINAL untuk dashboard, satu model per jam ke depan (1 sampai 24 jam):

  - Regresi XGBoost  : suhu, kelembapan, curah hujan, kecepatan angin  (4 model per horizon)
  - Klasifikasi XGBoost : peluang "hujan nyata" (curah hujan >= AMBANG_HUJAN_MM) (1 model per horizon)
    + kalibrasi probabilitas (isotonic) memakai data validasi

Semua model memakai fitur yang sama dengan perbandingan model:
  6 variabel x 24 jam terakhir + 4 fitur waktu (sin/cos jam & bulan)
XGBoost tidak butuh penskalaan, jadi model dilatih pada nilai asli (satuan asli).

Hasil:
  models/final/            -> model (*.ubj), kalibrasi.json, meta.json
  results/final_*.csv      -> bahan halaman Evaluasi Model di dashboard

Cara pakai:
    python latih_final.py             # lengkap, 24 horizon (sekitar 8 menit di mesin uji saya)
    python latih_final.py --cepat     # uji cepat dengan pohon lebih sedikit
    python latih_final.py --horizon-maks 6
"""

import argparse
import contextlib
import io
import json
import os
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score

import fitur
import konfig

BIN_KALIBRASI = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0001]
AMBANG_UJI    = [0.2, 0.3, 0.4, 0.5, 0.7]
H_IMPORTANCE  = {1, 3, 6, 12, 24}


def baca_argumen():
    p = argparse.ArgumentParser(description="Latih model final multi-horizon")
    p.add_argument("--horizon-maks", type=int, default=konfig.HORIZON_MAKS)
    p.add_argument("--ambang", type=float, default=konfig.AMBANG_HUJAN_MM)
    p.add_argument("--cepat", action="store_true", help="pohon lebih sedikit, untuk uji cepat")
    return p.parse_args()


def parameter(cepat):
    if cepat:
        return dict(n_estimators=200, learning_rate=0.1, early_stopping_rounds=15)
    return dict(n_estimators=1000, learning_rate=0.05, early_stopping_rounds=30)


def kelompok_fitur(variabel):
    """Nama variabel untuk tiap kolom fitur (untuk menjumlahkan pentingnya per variabel)."""
    nama = [v for _ in range(fitur.WINDOW) for v in variabel]
    return nama + ["waktu (jam & bulan)"] * 4


def main():
    a = baca_argumen()
    os.makedirs(konfig.FOLDER_MODEL, exist_ok=True)
    os.makedirs(konfig.FOLDER_HASIL, exist_ok=True)
    par = parameter(a.cepat)

    metrik_baris, hujan_baris, ambang_baris, kalib_baris, penting_baris = [], [], [], [], []
    kalibrasi = {}
    meta = {}
    mulai_total = time.time()

    for h in range(1, a.horizon_maks + 1):
        t0 = time.time()
        with contextlib.redirect_stdout(io.StringIO()):          # siapkan_data cukup berisik
            d = fitur.siapkan_data(horizon=h, skalakan=False)
        if not meta:
            meta = {
                "variabel": d["variabel"], "target": d["target"], "window_jam": fitur.WINDOW,
                "n_fitur": int(d["n_fitur_tabular"]), "ambang_hujan_mm": a.ambang,
                "periode_uji": list(d["periode_uji"]),
                "n_sampel": {"latih": len(d["y_latih"]), "val": len(d["y_val"]), "uji": len(d["y_uji"])},
                "xgboost_versi": xgb.__version__,
                "dilatih_pada": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                "mode_cepat": bool(a.cepat),
            }
        grup = kelompok_fitur(d["variabel"])

        # ─── Regresi: 4 target ───────────────────────────────────────────
        pred = np.zeros_like(d["y_uji"])
        for i, target in enumerate(d["target"]):
            m = xgb.XGBRegressor(max_depth=6, subsample=0.8, colsample_bytree=0.8,
                                 tree_method="hist", random_state=42, n_jobs=-1, **par)
            m.fit(d["X_tab_latih"], d["y_latih"][:, i],
                  eval_set=[(d["X_tab_val"], d["y_val"][:, i])], verbose=False)
            pred[:, i] = m.predict(d["X_tab_uji"])
            m.get_booster().save_model(f"{konfig.FOLDER_MODEL}/reg_h{h}_{target}.ubj")
            if h in H_IMPORTANCE:
                imp = pd.Series(m.feature_importances_).groupby(grup).sum()
                for var, nilai in imp.items():
                    penting_baris.append({"Horizon": h, "Model": f"Regresi: {target}",
                                          "Variabel": var, "Penting": float(nilai)})

        # Pembanding kedua: "jam yang sama kemarin" = nilai pada t + h - 24, yang ada di dalam jendela 24 jam
        n_var = len(d["variabel"])
        jendela_uji = d["X_tab_uji"][:, :fitur.WINDOW * n_var].reshape(len(d["y_uji"]), fitur.WINDOW, n_var)
        idx_target = [d["variabel"].index(t) for t in d["target"]]
        naif_harian = jendela_uji[:, h - 1, :][:, idx_target]

        for nama_model, y_pred in [("XGBoost", pred),
                                   ("Naif (nilai terakhir)", d["naif_uji"]),
                                   ("Naif harian (jam sama kemarin)", naif_harian)]:
            for target, mt in fitur.hitung_metrik(d["y_uji"], y_pred, d).items():
                metrik_baris.append({"Horizon": h, "Target": target, "Model": nama_model,
                                     "MAE": mt["MAE"], "RMSE": mt["RMSE"], "R2": mt["R2"]})

        # ─── Klasifikasi: peluang hujan nyata ────────────────────────────
        y_lat = (d["y_hujan_latih"] >= a.ambang).astype(int)
        y_val = (d["y_hujan_val"] >= a.ambang).astype(int)
        y_uji = (d["y_hujan_uji"] >= a.ambang).astype(int)
        clf = xgb.XGBClassifier(max_depth=4, subsample=0.8, colsample_bytree=0.8,
                                tree_method="hist", random_state=42, n_jobs=-1,
                                eval_metric="logloss", **par)
        clf.fit(d["X_tab_latih"], y_lat, eval_set=[(d["X_tab_val"], y_val)], verbose=False)
        clf.get_booster().save_model(f"{konfig.FOLDER_MODEL}/clf_h{h}.ubj")

        p_val = clf.predict_proba(d["X_tab_val"])[:, 1]
        p_uji_mentah = clf.predict_proba(d["X_tab_uji"])[:, 1]
        dikalibrasi = int(y_val.sum()) >= 20          # kalibrasi butuh cukup kejadian di data validasi
        if dikalibrasi:
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p_val, y_val)
            kalibrasi[str(h)] = {"x": iso.X_thresholds_.round(6).tolist(),
                                 "y": iso.y_thresholds_.round(6).tolist()}
            p_uji = np.interp(p_uji_mentah, iso.X_thresholds_, iso.y_thresholds_)
        else:
            p_uji = p_uji_mentah

        laju = float(y_lat.mean())
        brier = float(np.mean((p_uji - y_uji) ** 2))
        brier_klim = float(np.mean((laju - y_uji) ** 2))
        ada_dua_kelas = 0 < y_uji.sum() < len(y_uji)
        hujan_baris.append({
            "Horizon": h, "N_uji": len(y_uji), "N_hujan_uji": int(y_uji.sum()),
            "Laju_dasar_latih": laju, "Brier": brier,
            "Brier_mentah": float(np.mean((p_uji_mentah - y_uji) ** 2)),
            "Brier_klimatologi": brier_klim, "BSS": 1 - brier / brier_klim if brier_klim > 0 else np.nan,
            "AUC": float(roc_auc_score(y_uji, p_uji)) if ada_dua_kelas else np.nan,
            "AP": float(average_precision_score(y_uji, p_uji)) if ada_dua_kelas else np.nan,
            "Dikalibrasi": bool(dikalibrasi),
        })
        for amb in AMBANG_UJI:
            kena = p_uji >= amb
            tp = int((kena & (y_uji == 1)).sum())
            ambang_baris.append({
                "Horizon": h, "Ambang_peluang": amb, "N_peringatan": int(kena.sum()),
                "Presisi": tp / kena.sum() if kena.sum() else np.nan,
                "Recall": tp / y_uji.sum() if y_uji.sum() else np.nan})
        for lo, hi in zip(BIN_KALIBRASI[:-1], BIN_KALIBRASI[1:]):
            dalam = (p_uji >= lo) & (p_uji < hi)
            if dalam.sum():
                kalib_baris.append({"Horizon": h, "Bin": f"{lo:.2f}-{min(hi, 1):.2f}",
                                    "Rata_prediksi": float(p_uji[dalam].mean()),
                                    "Frekuensi_nyata": float(y_uji[dalam].mean()), "N": int(dalam.sum())})
        if h in H_IMPORTANCE:
            imp = pd.Series(clf.feature_importances_).groupby(grup).sum()
            for var, nilai in imp.items():
                penting_baris.append({"Horizon": h, "Model": "Klasifikasi: peluang hujan",
                                      "Variabel": var, "Penting": float(nilai)})

        sisa = (time.time() - mulai_total) / h * (a.horizon_maks - h)
        print(f"[OK] horizon {h:2d} jam selesai ({time.time() - t0:.0f} dtk) | sisa sekitar {sisa / 60:.1f} menit",
              flush=True)

    # ─── Simpan ───────────────────────────────────────────────────────────
    pd.DataFrame(metrik_baris).to_csv(f"{konfig.FOLDER_HASIL}/final_metrik_horizon.csv", index=False, encoding="utf-8")
    pd.DataFrame(hujan_baris).to_csv(f"{konfig.FOLDER_HASIL}/final_hujan_horizon.csv", index=False, encoding="utf-8")
    pd.DataFrame(ambang_baris).to_csv(f"{konfig.FOLDER_HASIL}/final_hujan_ambang.csv", index=False, encoding="utf-8")
    pd.DataFrame(kalib_baris).to_csv(f"{konfig.FOLDER_HASIL}/final_kalibrasi.csv", index=False, encoding="utf-8")
    pd.DataFrame(penting_baris).to_csv(f"{konfig.FOLDER_HASIL}/final_importance.csv", index=False, encoding="utf-8")
    with open(f"{konfig.FOLDER_MODEL}/kalibrasi.json", "w", encoding="utf-8") as f:
        json.dump(kalibrasi, f)
    meta["horizon_maks"] = a.horizon_maks
    with open(f"{konfig.FOLDER_MODEL}/meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"\n[SELESAI] {a.horizon_maks} horizon dalam {(time.time() - mulai_total) / 60:.1f} menit")
    print(f"          Model: {konfig.FOLDER_MODEL}/ | Hasil: {konfig.FOLDER_HASIL}/final_*.csv")
    try:
        import evaluasi_peringatan
        evaluasi_peringatan.main()
    except Exception as e:                      # jangan sampai pelatihan yang sudah selesai ikut gagal
        print(f"[PERINGATAN] Evaluasi peringatan gagal: {e}. Jalankan manual: python evaluasi_peringatan.py")
    import latih_cuaca                          # model kategori cuaca ikut dilatih ulang
    latih_cuaca.main(a.horizon_maks, a.cepat)
    print("          Berikutnya: python -m streamlit run dashboard.py")


if __name__ == "__main__":
    main()
