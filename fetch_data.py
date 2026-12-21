"""
fetch_data.py
=============
Mengambil data cuaca HISTORIS untuk Kota Semarang dari Open-Meteo Archive API.
Digunakan untuk melatih model Machine Learning.

Kolom keluaran (sesuai yang diwajibkan perbarui_data.py):
  suhu, kelembaban, curah_hujan, kec_angin, tekanan, tutupan_awan
"""

import requests
import pandas as pd
import os
import argparse

# ─── Konfigurasi ─────────────────────────────────────────────────────────────
LATITUDE  = -6.9667
LONGITUDE = 110.4167
TIMEZONE  = "Asia/Jakarta"

# Variabel tekanan dari Open-Meteo: "surface_pressure" atau "pressure_msl".
# Pilih yang SAMA dengan data lama. Cek nilai kolom `tekanan` di CSV lama:
#   sekitar 1008-1013 hPa -> "pressure_msl"
#   sekitar 1000 atau lebih rendah -> "surface_pressure"
VARIABEL_TEKANAN = "surface_pressure"

# Tambahkan lag & rolling untuk tekanan dan tutupan awan.
# Jika CSV lama TIDAK punya kolom tekanan_lag1 dst., ubah ke False.
FITUR_LAG_TEKANAN_AWAN = True

WEATHER_CODE_MAP = {
    0:  "Cerah",
    1:  "Cerah sebagian", 2: "Berawan sebagian", 3: "Berawan",
    45: "Berkabut",       48: "Berkabut beku",
    51: "Gerimis ringan", 53: "Gerimis sedang",  55: "Gerimis lebat",
    61: "Hujan ringan",   63: "Hujan sedang",    65: "Hujan lebat",
    71: "Salju ringan",
    80: "Hujan lokal ringan", 81: "Hujan lokal sedang", 82: "Hujan lokal lebat",
    95: "Badai petir",    96: "Badai petir + hujan es", 99: "Badai petir berat",
}

def map_label(code):
    if code == 0:             return "Cerah"
    elif code in [1,2,3,45,48]: return "Berawan"
    elif code in [51,53,55,61,63,80,81]: return "Hujan Ringan"
    else:                     return "Hujan Lebat"

# ─── Fetch Historis ──────────────────────────────────────────────────────────
def fetch_history(start_date: str, end_date: str) -> pd.DataFrame:
    print(f"[INFO] Mengambil data historis dari {start_date} hingga {end_date}...")

    # MENGGUNAKAN ARCHIVE API UNTUK DATA LAMA
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude":       LATITUDE,
        "longitude":      LONGITUDE,
        "start_date":     start_date,
        "end_date":       end_date,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "wind_speed_10m",
            VARIABEL_TEKANAN,
            "cloud_cover",
            "weather_code",
        ],
        "timezone":       TIMEZONE,
        "wind_speed_unit": "ms",
    }

    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    hourly = data["hourly"]

    df = pd.DataFrame({
        "datetime":     pd.to_datetime(hourly["time"]),
        "suhu":         hourly["temperature_2m"],
        "kelembaban":   hourly["relative_humidity_2m"],
        "curah_hujan":  hourly["precipitation"],
        "kec_angin":    hourly["wind_speed_10m"],
        "tekanan":      hourly[VARIABEL_TEKANAN],
        "tutupan_awan": hourly["cloud_cover"],
        "weather_code": [c if c is not None else 0 for c in hourly["weather_code"]],
    })

    # Semua data historis adalah observasi, bukan forecast
    df["is_forecast"] = False

    # ─── Fitur waktu ─────────────────────────────────────────────────────────
    df["tanggal"]  = df["datetime"].dt.date
    df["jam"]      = df["datetime"].dt.hour
    df["bulan"]    = df["datetime"].dt.month
    df["hari_ke"]  = df["datetime"].dt.dayofyear

    # ─── Label cuaca ─────────────────────────────────────────────────────────
    df["weather_desc"] = df["weather_code"].map(lambda c: WEATHER_CODE_MAP.get(c, "Tidak diketahui"))
    df["label_cuaca"]  = df["weather_code"].map(map_label)

    # ─── Lag features & Rolling Mean ─────────────────────────────────────────
    for lag in [1, 2, 3]:
        df[f"suhu_lag{lag}"]        = df["suhu"].shift(lag)
        df[f"curah_hujan_lag{lag}"] = df["curah_hujan"].shift(lag)
        df[f"kelembaban_lag{lag}"]  = df["kelembaban"].shift(lag)
        if FITUR_LAG_TEKANAN_AWAN:
            df[f"tekanan_lag{lag}"]      = df["tekanan"].shift(lag)
            df[f"tutupan_awan_lag{lag}"] = df["tutupan_awan"].shift(lag)

    df["suhu_roll24"]        = df["suhu"].rolling(24).mean()
    df["curah_hujan_roll24"] = df["curah_hujan"].rolling(24).mean()
    if FITUR_LAG_TEKANAN_AWAN:
        df["tekanan_roll24"]      = df["tekanan"].rolling(24).mean()
        df["tutupan_awan_roll24"] = df["tutupan_awan"].rolling(24).mean()

    # Hapus baris NaN awal (akibat lag & rolling)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"[OK] Data siap: {len(df)} jam observasi historis")
    return df

def simpan_data(df: pd.DataFrame, path: str):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[OK] Disimpan → {path}")

# ─── Entry point dengan Argparse ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch Data Cuaca Historis")
    parser.add_argument("--start", type=str, required=True, help="Format YYYY-MM-DD")
    parser.add_argument("--end", type=str, required=True, help="Format YYYY-MM-DD")
    args = parser.parse_args()

    # Pastikan file disimpan dengan nama yang dicari oleh train_model.py
    OUTPUT_FILE = "data/cuaca_semarang.csv"

    df = fetch_history(args.start, args.end)
    simpan_data(df, OUTPUT_FILE)