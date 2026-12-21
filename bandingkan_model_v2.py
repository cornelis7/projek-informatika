"""
bandingkan_model_v2.py
======================
Perbandingan Linear Regression, XGBoost, dan LSTM yang lebih tegas untuk memilih model.

Perbedaan dari bandingkan_model.py:
  - XGBoost & LSTM dilatih beberapa kali dengan seed berbeda -> hasil rata-rata ± sebaran
  - ada R² dan "skor relatif" terhadap pembanding naif (satu angka untuk memilih model)
  - ada metrik KEJADIAN hujan (presisi & recall) -> relevan untuk peringatan dini
  - opsi untuk eksperimen: tanpa tekanan & awan, tanpa sin/cos, horizon lain

Contoh:
    python bandingkan_model_v2.py                          # utama, 5 seed
    python bandingkan_model_v2.py --tanpa-tekanan-awan --nama tanpa_tekanan_awan
    python bandingkan_model_v2.py --waktu mentah --nama tanpa_sincos
    python bandingkan_model_v2.py --horizon 6 --nama horizon6
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import fitur
import model_linear
import model_lstm
import model_xgboost

NAIF = "Naif (nilai terakhir)"


def baca_argumen():
    p = argparse.ArgumentParser(description="Perbandingan 3 model (v2)")
    p.add_argument("--seeds", type=int, default=5, help="jumlah seed untuk XGBoost & LSTM")
    p.add_argument("--tanpa-tekanan-awan", action="store_true")
    p.add_argument("--waktu", choices=["sincos", "mentah"], default="sincos")
    p.add_argument("--horizon", type=int, default=fitur.HORIZON)
    p.add_argument("--ambang-hujan", type=float, nargs="+", default=[1.0, 5.0],
                   help="ambang kejadian hujan (mm/jam) untuk presisi/recall")
    p.add_argument("--nama", default="utama", help="nama percobaan (untuk nama file hasil)")
    return p.parse_args()


def main():
    a = baca_argumen()
    d = fitur.siapkan_data(tanpa_tekanan_awan=a.tanpa_tekanan_awan,
                           waktu=a.waktu, horizon=a.horizon)
    os.makedirs("results", exist_ok=True)

    metrik_baris, kejadian_baris = [], []

    def catat(model, seed, y_pred):
        for t, m in fitur.hitung_metrik(d["y_uji"], y_pred, d).items():
            metrik_baris.append({"Model": model, "Seed": seed, "Target": t, **m})
        for ambang, m in fitur.hitung_kejadian_hujan(d["y_uji"], y_pred, d, a.ambang_hujan).items():
            kejadian_baris.append({"Model": model, "Seed": seed, "Ambang_mm_jam": ambang, **m})

    catat(NAIF, 0, d["naif_uji"])

    print("\n===== Linear Regression (deterministik, 1x) =====")
    _, y_pred = model_linear.latih_dan_prediksi(d)
    catat("Linear Regression", 0, y_pred)

    selesai = 0
    try:
        for seed in range(a.seeds):
            print(f"\n===== seed {seed + 1}/{a.seeds} =====")
            mulai = time.time()
            y_xgb = model_xgboost.latih_dan_prediksi(d, seed=seed)[1]
            y_lstm = model_lstm.latih_dan_prediksi(d, seed=seed)[1]
            catat("XGBoost", seed, y_xgb)      # dicatat bersamaan, supaya jumlah seed kedua model sama
            catat("LSTM", seed, y_lstm)
            selesai += 1
            print(f"[OK] seed {seed} selesai dalam {time.time() - mulai:.0f} detik")
    except KeyboardInterrupt:
        print(f"\n[DIHENTIKAN] Ctrl+C ditekan. Hasil dihitung dari {selesai} seed yang sudah selesai.")

    if selesai == 0:
        print("Belum ada seed yang selesai, jadi belum ada hasil untuk XGBoost dan LSTM. "
              "Jalankan lagi dan biarkan sampai seed pertama selesai.")
        return

    metrik = pd.DataFrame(metrik_baris)
    kejadian = pd.DataFrame(kejadian_baris)
    metrik.to_csv(f"results/v2_{a.nama}_detail.csv", index=False, encoding="utf-8")
    kejadian.to_csv(f"results/v2_{a.nama}_kejadian_hujan.csv", index=False, encoding="utf-8")

    # ─── Ringkasan: rata-rata ± sebaran antar seed ────────────────────────
    urut = [NAIF, "Linear Regression", "XGBoost", "LSTM"]
    rata = metrik.groupby(["Model", "Target"])[["MAE", "RMSE", "R2"]].mean()
    sebaran = metrik.groupby(["Model", "Target"])[["MAE", "RMSE", "R2"]].std().fillna(0)

    def tabel(kolom, desimal=3):
        teks = rata[kolom].map(lambda x: f"{x:.{desimal}f}") + " ± " + \
               sebaran[kolom].map(lambda x: f"{x:.{desimal}f}")
        return teks.unstack("Target").reindex(urut)

    # Skor relatif: galat model dibagi galat naif, dirata-ratakan antar target (<1 = lebih baik dari naif)
    skor = {}
    for kolom in ["MAE", "RMSE"]:
        rel = rata[kolom].unstack("Target").reindex(urut)
        rel = rel.div(rel.loc[NAIF], axis=1)
        skor[f"Skor {kolom} relatif"] = rel.mean(axis=1)
    skor_df = pd.DataFrame(skor)
    rmse_tbl = rata["RMSE"].unstack("Target").reindex(urut)
    skor_df["Target dimenangkan (RMSE)"] = [
        int((rmse_tbl.drop(index=NAIF).idxmin() == m).sum()) if m != NAIF else 0 for m in urut]

    ringkasan = rata.reset_index().merge(
        sebaran.reset_index(), on=["Model", "Target"], suffixes=("_rata", "_sd"))
    ringkasan.to_csv(f"results/v2_{a.nama}_ringkasan.csv", index=False, encoding="utf-8")
    skor_df.to_csv(f"results/v2_{a.nama}_skor.csv", encoding="utf-8")

    with open(f"results/v2_{a.nama}_config.json", "w", encoding="utf-8") as f:
        json.dump({"nama": a.nama, "variabel": d["variabel"], "target": d["target"],
                   "window_jam": fitur.WINDOW, "horizon_jam": d["horizon"], "waktu": d["waktu"],
                   "n_seed": selesai, "n_fitur_tabular": d["n_fitur_tabular"],
                   "n_sampel_uji": int(len(d["y_uji"])), "ambang_hujan": a.ambang_hujan},
                  f, indent=2, ensure_ascii=False)

    # ─── Cetak ────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"Percobaan: {a.nama} | variabel: {len(d['variabel'])} | horizon: {d['horizon']} jam "
          f"| waktu: {d['waktu']} | seed selesai: {selesai}")
    for kolom, ket in [("MAE", "MAE (makin kecil makin baik)"), ("RMSE", "RMSE"),
                       ("R2", "R² (makin dekat 1 makin baik)")]:
        print(f"\n{ket}, rata-rata ± sebaran antar seed:")
        print(tabel(kolom).to_string())

    print("\nSkor relatif terhadap naif (<1 = lebih baik dari naif; makin kecil makin baik):")
    print(skor_df.round(3).to_string())

    print("\nDeteksi kejadian hujan (rata-rata antar seed):")
    kj = kejadian.groupby(["Ambang_mm_jam", "Model"])[["Presisi", "Recall", "F1", "N_kejadian"]].mean()
    print(kj.round(3).to_string())

    terpilih = skor_df.drop(index=NAIF)["Skor RMSE relatif"].idxmin()
    print(f"\n>>> Model dengan skor RMSE relatif terendah: {terpilih}")
    print(f"[OK] Hasil tersimpan di results/v2_{a.nama}_*.csv")


if __name__ == "__main__":
    main()
