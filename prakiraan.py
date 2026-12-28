"""
prakiraan.py
============
Mesin prakiraan untuk dashboard (tanpa Streamlit, jadi bisa diuji dan dipakai ulang untuk
notifikasi nanti).

Alur:
  1. ambil_data_terkini()  -> 24+ jam terakhir dari Open-Meteo (hanya jam yang sudah lewat)
  2. prakirakan()          -> model memprediksi 1..24 jam ke depan dari riwayat itu SAJA
  3. tentukan_status()     -> peringatan Aman / Waspada / Siaga dari peluang hujan

PENTING: model hanya melihat riwayat yang sudah terjadi. Prakiraan Open-Meteo untuk jam
ke depan diambil terpisah, hanya sebagai PEMBANDING, dan tidak pernah masuk ke model.
"""

import json
import os

import numpy as np
import pandas as pd
import requests
import xgboost as xgb

import cuaca
import konfig

URL_FORECAST = "https://api.open-meteo.com/v1/forecast"

# Nama kolom kita -> nama variabel di Open-Meteo (sama dengan fetch_data.py)
NAMA_API = {
    "suhu": "temperature_2m",
    "kelembaban": "relative_humidity_2m",
    "curah_hujan": "precipitation",
    "kec_angin": "wind_speed_10m",
    "tekanan": "surface_pressure",
    "tutupan_awan": "cloud_cover",
}
TARGET_REG = ["suhu", "kelembaban", "curah_hujan", "kec_angin"]


# ─── 1. Model ─────────────────────────────────────────────────────────────────
def model_tersedia():
    return os.path.exists(f"{konfig.FOLDER_MODEL}/meta.json")


def muat_model():
    """Muat semua model hasil latih_final.py."""
    folder = konfig.FOLDER_MODEL
    with open(f"{folder}/meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    kalibrasi = {}
    if os.path.exists(f"{folder}/kalibrasi.json"):
        with open(f"{folder}/kalibrasi.json", encoding="utf-8") as f:
            kalibrasi = {int(h): v for h, v in json.load(f).items()}

    def buka(path):
        b = xgb.Booster()
        b.load_model(path)
        return b

    reg, clf = {}, {}
    for h in range(1, meta["horizon_maks"] + 1):
        clf[h] = buka(f"{folder}/clf_h{h}.ubj")
        for t in meta["target"]:
            reg[(h, t)] = buka(f"{folder}/reg_h{h}_{t}.ubj")
    # Model kategori cuaca (latih_cuaca.py). Kalau belum ada, prakiraan tetap jalan tanpa kategori.
    paths = {h: f"{folder}/cuaca_h{h}.ubj" for h in clf}
    kategori = {h: buka(p) for h, p in paths.items()} if all(map(os.path.exists, paths.values())) else {}
    return {"meta": meta, "reg": reg, "clf": clf, "kalibrasi": kalibrasi, "cuaca": kategori}


# ─── 2. Data terkini ──────────────────────────────────────────────────────────
def waktu_sekarang():
    """Waktu lokal (WIB) dibulatkan ke jam, tanpa zona waktu."""
    return pd.Timestamp.now(tz=konfig.TIMEZONE).tz_localize(None).floor("h")


def ambil_data_terkini(variabel, past_days=3, sekarang=None):
    """
    Ambil data dari Open-Meteo Forecast API.
      riwayat    : jam-jam yang SUDAH LEWAT (<= sekarang)  -> masukan model
      pembanding : prakiraan Open-Meteo untuk 24 jam ke depan -> hanya untuk dibandingkan
    """
    params = {
        "latitude": konfig.LATITUDE, "longitude": konfig.LONGITUDE,
        "hourly": ",".join(NAMA_API[v] for v in variabel),
        "past_days": past_days, "forecast_days": 2,
        "timezone": konfig.TIMEZONE, "wind_speed_unit": "ms",
    }
    r = requests.get(URL_FORECAST, params=params, timeout=20)
    r.raise_for_status()
    h = r.json()["hourly"]

    df = pd.DataFrame({"datetime": pd.to_datetime(h["time"])})
    for v in variabel:
        df[v] = h[NAMA_API[v]]

    sekarang = sekarang if sekarang is not None else waktu_sekarang()
    riwayat = df[df["datetime"] <= sekarang].dropna().reset_index(drop=True)
    pembanding = df[(df["datetime"] > sekarang) &
                    (df["datetime"] <= sekarang + pd.Timedelta(hours=konfig.HORIZON_MAKS))
                    ].reset_index(drop=True)

    if len(riwayat) < 24:
        raise ValueError(f"Data riwayat kurang: hanya {len(riwayat)} jam (butuh minimal 24).")
    selisih = riwayat["datetime"].diff().dropna()
    if not (selisih.iloc[-23:] == pd.Timedelta(hours=1)).all():
        raise ValueError("Ada jam yang hilang di 24 jam terakhir.")
    return {"riwayat": riwayat, "pembanding": pembanding, "sekarang": sekarang}


# ─── 3. Fitur: HARUS identik dengan fitur.py saat pelatihan ───────────────────
def vektor_fitur(jendela, waktu_target):
    """
    jendela      : array (24, F) berisi 24 jam terakhir, jam tertua di baris pertama
    waktu_target : Timestamp jam yang diprediksi
    Hasil: 24*F nilai (diratakan jam demi jam) + [sin jam, cos jam, sin bulan, cos bulan]
    """
    jam, bulan = waktu_target.hour, waktu_target.month
    waktu = [np.sin(2 * np.pi * jam / 24), np.cos(2 * np.pi * jam / 24),
             np.sin(2 * np.pi * bulan / 12), np.cos(2 * np.pi * bulan / 12)]
    return np.concatenate([jendela.ravel(), waktu])[None, :]


def _prediksi_horizon(model, jendela, t_akhir, h):
    x = xgb.DMatrix(vektor_fitur(jendela, t_akhir + pd.Timedelta(hours=h)))
    hasil = {t: float(model["reg"][(h, t)].predict(x)[0]) for t in model["meta"]["target"]}
    hasil["curah_hujan"] = max(hasil["curah_hujan"], 0.0)
    hasil["kelembaban"] = min(max(hasil["kelembaban"], 0.0), 100.0)
    hasil["kec_angin"] = max(hasil["kec_angin"], 0.0)

    p = float(model["clf"][h].predict(x)[0])
    kal = model["kalibrasi"].get(h)
    if kal:
        p = float(np.interp(p, kal["x"], kal["y"]))
    hasil["peluang_hujan"] = min(max(p, 0.0), 1.0)

    if model.get("cuaca"):
        bagian = cuaca.bagi_peluang(model["cuaca"][h].predict(x)[0], hasil["peluang_hujan"])
        for (kunci, _, _), nilai in zip(cuaca.KELAS, bagian):
            hasil[f"p_{kunci}"] = float(nilai)
    return hasil


# ─── 4. Prakiraan 24 jam ──────────────────────────────────────────────────────
def prakirakan(model, riwayat):
    """Prakiraan 1..horizon_maks jam ke depan dari 24 jam terakhir di `riwayat`."""
    variabel = model["meta"]["variabel"]
    jendela = riwayat[variabel].iloc[-24:].to_numpy(dtype=float)
    t_akhir = riwayat["datetime"].iloc[-1]
    baris = []
    for h in range(1, model["meta"]["horizon_maks"] + 1):
        baris.append({"waktu": t_akhir + pd.Timedelta(hours=h), "jam_ke_depan": h,
                      **_prediksi_horizon(model, jendela, t_akhir, h)})
    return pd.DataFrame(baris)


def backtest(model, riwayat, h=3, n_jam=24):
    """
    Uji diri sendiri: untuk tiap jam T dalam n_jam terakhir, apa yang DIPREDIKSI model
    h jam sebelumnya (hanya dari data sampai T-h) dibandingkan dengan yang TERJADI?
    """
    variabel = model["meta"]["variabel"]
    baris = []
    for i in range(len(riwayat) - n_jam, len(riwayat)):
        akhir = i - h
        if akhir - 23 < 0:
            continue
        jendela = riwayat[variabel].iloc[akhir - 23: akhir + 1].to_numpy(dtype=float)
        t_akhir = riwayat["datetime"].iloc[akhir]
        pred = _prediksi_horizon(model, jendela, t_akhir, h)
        nyata = riwayat.iloc[i]
        baris.append({"waktu": riwayat["datetime"].iloc[i],
                      **{f"pred_{k}": v for k, v in pred.items()},
                      **{f"nyata_{t}": float(nyata[t]) for t in model["meta"]["target"]},
                      "nyata_hujan": float(nyata["curah_hujan"] >= model["meta"]["ambang_hujan_mm"])})
    return pd.DataFrame(baris)


# ─── 5. Peringatan ────────────────────────────────────────────────────────────
LEVEL = ["Aman", "Waspada", "Siaga"]


def level_dari_peluang(p):
    if p >= konfig.PELUANG_SIAGA:
        return "Siaga"
    if p >= konfig.PELUANG_WASPADA:
        return "Waspada"
    return "Aman"


def tentukan_status(pr, jendela=None):
    """Status peringatan dari peluang hujan tertinggi dalam `jendela` jam ke depan."""
    jendela = jendela or konfig.JENDELA_PERINGATAN_JAM
    kepala = pr.iloc[:jendela]
    baris = kepala.loc[kepala["peluang_hujan"].idxmax()]
    return {"level": level_dari_peluang(float(baris["peluang_hujan"])),
            "peluang_maks": float(baris["peluang_hujan"]),
            "waktu_puncak": baris["waktu"], "jam_ke_depan": int(baris["jam_ke_depan"]),
            "jendela": jendela}
