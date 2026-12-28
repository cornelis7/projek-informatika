"""
cuaca.py
========
Definisi kategori cuaca dan cara membagi 100% peluang ke dalam kategori itu.
"""

import numpy as np

import konfig

# (kunci, nama, ikon). Tiga pertama = TIDAK hujan berarti (< AMBANG_HUJAN_MM), dua terakhir = hujan.
KELAS = [
    ("cerah", "Cerah", "☀️"),
    ("berawan", "Berawan", "☁️"),
    ("gerimis", "Gerimis", "🌦️"),
    ("ringan", "Hujan ringan", "🌧️"),
    ("lebat", "Hujan sedang-lebat", "⛈️"),
]
N_KERING = 3


def beri_label(curah_hujan, tutupan_awan):
    """Nomor kategori (0..4) untuk tiap jam."""
    hujan, awan = np.asarray(curah_hujan), np.asarray(tutupan_awan)
    return np.select(
        [hujan >= konfig.BATAS_HUJAN_LEBAT_MM, hujan >= konfig.AMBANG_HUJAN_MM,
         hujan >= konfig.BATAS_GERIMIS_MM, awan >= konfig.BATAS_BERAWAN_PERSEN],
        [4, 3, 2, 1], default=0)


def bagi_peluang(p_model, p_hujan):
    """
    Samakan hasil model kategori dengan peluang hujan yang sudah dikalibrasi:
    gerimis + berawan + cerah = 1 - p_hujan, dan ringan + lebat = p_hujan.
    """
    p = np.clip(np.asarray(p_model, dtype=float), 1e-9, None)
    kering, basah = p[:N_KERING], p[N_KERING:]
    return np.concatenate([kering / kering.sum() * (1 - p_hujan), basah / basah.sum() * p_hujan])


def persen_bulat(peluang):
    """Bulatkan ke persen sehingga jumlahnya tetap tepat 100."""
    x = np.asarray(peluang, dtype=float) * 100
    hasil = np.floor(x).astype(int)
    for i in np.argsort(hasil - x, kind="stable")[: 100 - hasil.sum()]:
        hasil[i] += 1
    return hasil.tolist()


def kondisi(persen):
    """
    (ikon, nama) untuk satu jam. Hujan jarang menjadi kategori terbesar, jadi begitu peluang hujan
    mencapai ambang Waspada, jam itu ditandai "Berpotensi hujan ...".
    """
    if sum(persen[N_KERING:]) >= konfig.PELUANG_WASPADA * 100:
        _, nama, ikon = KELAS[max(range(N_KERING, len(KELAS)), key=persen.__getitem__)]
        return ikon, f"Berpotensi {nama.lower()}"
    _, nama, ikon = KELAS[max(range(N_KERING), key=persen.__getitem__)]
    return ikon, nama
