"""
perbarui_data.py
================
Memperbarui data historis (data/cuaca_semarang.csv) ke tanggal terbaru dengan AMAN.

Yang dilakukan, berurutan:
  1. mengunduh ulang SELURUH rentang (dari tanggal awal data sampai tanggal akhir) lewat fetch_data.py
     (diunduh ulang, bukan ditempel, supaya seluruh deret berasal dari sumber yang sama)
  2. memeriksa hasilnya: kolom lengkap, tanpa nilai kosong, jam berurutan tanpa celah
  3. membandingkan bagian yang tumpang tindih dengan data lama (apakah sumber data berubah?)
  4. HANYA jika semua pemeriksaan lolos: mencadangkan berkas lama ke data/backup/, lalu menimpanya

Jika ada yang tidak beres, berkas lama TIDAK diubah.

Cara pakai (dari folder proyek):
    python perbarui_data.py                    # sampai (hari ini - 6 hari)
    python perbarui_data.py --end 2026-12-08   # tanggal akhir sendiri
    python perbarui_data.py --simulasi         # unduh dan periksa saja, tanpa menimpa apa pun
"""

import argparse
import os
import shutil
import sys

import pandas as pd

import fetch_data

CSV = "data/cuaca_semarang.csv"
FOLDER_CADANGAN = "data/backup"
JEDA_HARI = 6          # Archive API punya jeda sekitar 5 hari untuk data terbaru; 6 hari lebih aman
VARIABEL = ["suhu", "kelembaban", "curah_hujan", "kec_angin", "tekanan", "tutupan_awan"]
BATAS_BEDA = 0.05      # selisih rata-rata > 5% simpangan baku dianggap "sumber data berubah"


def hari_ini():
    return pd.Timestamp.now(tz=fetch_data.TIMEZONE).tz_localize(None).normalize()


def periksa_celah(df):
    """Kembalikan daftar (dari, sampai) untuk setiap celah jam pada deret."""
    selisih = df["datetime"].diff()
    idx = selisih.index[(selisih != pd.Timedelta(hours=1)) & selisih.notna()]
    return [(df["datetime"].iloc[i - 1], df["datetime"].iloc[i]) for i in idx]


def bandingkan_dengan_lama(lama, baru):
    """Selisih pada jam yang ada di kedua data. Kembalikan (tabel, jumlah_jam_tumpang_tindih)."""
    gabung = lama.merge(baru, on="datetime", suffixes=("_lama", "_baru"))
    baris = []
    for v in VARIABEL:
        selisih = (gabung[f"{v}_baru"] - gabung[f"{v}_lama"]).abs()
        sd = lama[v].std()
        baris.append({"Variabel": v, "Selisih rata-rata": selisih.mean(), "Selisih maks": selisih.max(),
                      "Jam berbeda": int((selisih > 1e-9).sum()), "Relatif thd SD": selisih.mean() / sd if sd else 0})
    return pd.DataFrame(baris), len(gabung)


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    p = argparse.ArgumentParser(description="Perbarui data historis dengan aman")
    p.add_argument("--start", help="tanggal awal YYYY-MM-DD (bawaan: tanggal awal data sekarang)")
    p.add_argument("--end", help=f"tanggal akhir YYYY-MM-DD (bawaan: hari ini - {JEDA_HARI} hari)")
    p.add_argument("--simulasi", action="store_true", help="unduh dan periksa saja, tanpa menimpa berkas")
    a = p.parse_args()

    lama = pd.read_csv(CSV, parse_dates=["datetime"]) if os.path.exists(CSV) else None
    start = a.start or (lama["datetime"].min().strftime("%Y-%m-%d") if lama is not None else "2022-01-01")
    end = a.end or (hari_ini() - pd.Timedelta(days=JEDA_HARI)).strftime("%Y-%m-%d")
    if lama is not None:
        print(f"Data sekarang : {lama['datetime'].min():%Y-%m-%d %H:%M} s.d. {lama['datetime'].max():%Y-%m-%d %H:%M} "
              f"({len(lama):,} jam)")
    print(f"Meminta data  : {start} s.d. {end}\n")

    # ── 1. Unduh ─────────────────────────────────────────────────────────
    try:
        baru = fetch_data.fetch_history(start, end)
    except Exception as e:
        print(f"\n[BATAL] Gagal mengunduh data: {type(e).__name__}: {str(e)[:200]}")
        print("Berkas lama tidak diubah. Periksa internet, atau coba lagi nanti "
              "(batas pemakaian gratis Open-Meteo bisa tercapai).")
        return 1

    # ── 2. Pemeriksaan ───────────────────────────────────────────────────
    masalah = []
    kurang = [v for v in VARIABEL if v not in baru.columns]
    if kurang:
        masalah.append(f"kolom tidak ada: {kurang}")
    else:
        kosong = int(baru[VARIABEL].isna().sum().sum())
        if kosong:
            masalah.append(f"ada {kosong} nilai kosong")
    celah = periksa_celah(baru)
    if celah:
        contoh = "; ".join(f"{d:%Y-%m-%d %H:%M} -> {s:%Y-%m-%d %H:%M}" for d, s in celah[:3])
        masalah.append(f"ada {len(celah)} celah jam (contoh: {contoh})")
    if lama is not None and baru["datetime"].max() < lama["datetime"].max():
        masalah.append(f"data baru berakhir lebih awal ({baru['datetime'].max():%Y-%m-%d %H:%M}) "
                       f"daripada data lama ({lama['datetime'].max():%Y-%m-%d %H:%M})")

    print(f"\nData baru     : {baru['datetime'].min():%Y-%m-%d %H:%M} s.d. {baru['datetime'].max():%Y-%m-%d %H:%M} "
          f"({len(baru):,} jam)")
    if lama is not None:
        print(f"Penambahan    : {len(baru) - len(lama):+,} jam")
    if baru["datetime"].max() < pd.Timestamp(end) + pd.Timedelta(hours=23) and not masalah:
        print(f"Catatan       : data baru berakhir sebelum tanggal yang diminta ({end}); "
              "jam terakhir belum tersedia di Open-Meteo, dan itu wajar.")

    # ── 3. Bandingkan dengan data lama ───────────────────────────────────
    if lama is not None and not kurang:
        tabel, n_tumpang = bandingkan_dengan_lama(lama, baru)
        print(f"\nPerbandingan pada {n_tumpang:,} jam yang ada di kedua data:")
        print(tabel.round(4).to_string(index=False))
        if (tabel["Relatif thd SD"] > BATAS_BEDA).any():
            print("\n[PERINGATAN] Nilai lama dan baru berbeda cukup besar pada jam yang sama. Kemungkinan sumber atau "
                  "versi data Open-Meteo berubah. Model sebaiknya dilatih ulang, dan validasi BMKG diulang "
                  "(python validasi_bmkg.py).")
        elif (tabel["Jam berbeda"] > 0).any():
            print("\nCatatan: ada sedikit jam yang berbeda, wajar bila Open-Meteo merevisi data terbaru "
                  "(data beberapa hari terakhir bersifat awal).")
        else:
            print("\nBagian lama identik dengan data baru: sumber data konsisten.")

    # ── 4. Keputusan ─────────────────────────────────────────────────────
    if masalah:
        print("\n[BATAL] Pemeriksaan gagal, berkas lama TIDAK diubah:")
        for m in masalah:
            print("  -", m)
        return 1
    if a.simulasi:
        print("\n[SIMULASI] Semua pemeriksaan lolos. Tidak ada berkas yang diubah. "
              "Jalankan tanpa --simulasi untuk menerapkan.")
        return 0

    if lama is not None:
        os.makedirs(FOLDER_CADANGAN, exist_ok=True)
        cadangan = os.path.join(FOLDER_CADANGAN, f"cuaca_semarang_{pd.Timestamp.now():%Y%m%d_%H%M}.csv")
        shutil.copy2(CSV, cadangan)
        print(f"\nCadangan data lama: {cadangan}")
    fetch_data.simpan_data(baru, CSV)
    print("\nSelesai. Langkah berikutnya:")
    print("  1. python latih_final.py          (wajib: agar model memakai data baru; hasil evaluasi ikut berubah)")
    print("  2. python -m streamlit run dashboard.py")
    print("  3. (opsional) python bandingkan_model_v2.py --seeds 3   agar tab perbandingan 3 model ikut diperbarui")
    return 0


if __name__ == "__main__":
    sys.exit(main())
