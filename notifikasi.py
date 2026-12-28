"""
notifikasi.py
=============
Peringatan dini hujan lewat Telegram (dan WhatsApp, opsional) + riwayat peringatan.

Skrip ini berjalan TERPISAH dari dashboard. Dashboard hanya menampilkan status dan riwayat;
yang mengecek dan mengirim pesan adalah skrip ini.

Alur satu kali pengecekan:
  1. ambil 24 jam terakhir dari Open-Meteo, buat prakiraan, tentukan status (Aman/Waspada/Siaga)
  2. putuskan() : kirim pesan atau tidak? (anti-spam: hanya saat status naik, pengingat berkala,
                  atau saat sudah kembali aman)
  3. kirim ke saluran yang diatur, lalu catat ke data/riwayat_peringatan.csv

Pengaturan rahasia (token, ID chat) dibaca dari berkas .env atau variabel lingkungan,
TIDAK pernah ditulis di kode. Lihat .env.contoh dan PETUNJUK_NOTIFIKASI.md.

Cara pakai:
    python notifikasi.py --cari-chat-id     # mencari ID chat Telegram-mu (setelah menyapa bot)
    python notifikasi.py --uji              # kirim pesan uji ke saluran yang aktif
    python notifikasi.py --simulasi         # lihat apa yang akan terjadi, TANPA mengirim
    python notifikasi.py --sekali           # cek sekali, kirim bila perlu (untuk dijadwalkan)
    python notifikasi.py --loop             # cek terus-menerus tiap INTERVAL_CEK_MENIT menit
    python notifikasi.py --demo Waspada     # kirim contoh pesan peringatan (diberi label UJI COBA)
    python notifikasi.py --status           # tampilkan status terakhir dan riwayat singkat
"""

import argparse
import json
import os
import sys
import time

import pandas as pd
import requests

import cuaca
import konfig
import prakiraan

FOLDER_PROYEK = os.path.dirname(os.path.abspath(__file__))
URUT_LEVEL = {"Aman": 0, "Waspada": 1, "Siaga": 2}
KOLOM_RIWAYAT = ["waktu_cek", "level", "peluang_maks", "waktu_puncak", "jam_ke_depan",
                 "dikirim", "alasan", "saluran", "hasil_kirim"]
BULAN_ID = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


# ─── 1. Pengaturan rahasia ────────────────────────────────────────────────────
KUNCI_ENV = ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "FONNTE_TOKEN", "WHATSAPP_TARGET")


def muat_env(path=".env"):
    """Baca rahasia dari Streamlit secrets (bila tersedia) dan berkas .env sederhana.
    Tidak menimpa variabel lingkungan yang sudah ada."""
    try:
        import streamlit as st
        for kunci in KUNCI_ENV:
            if kunci in st.secrets:
                nilai = str(st.secrets[kunci]).strip()
                if nilai:
                    os.environ.setdefault(kunci, nilai)
    except Exception:
        pass
    if not os.path.exists(path):
        return False
    with open(path, encoding="utf-8-sig") as f:
        for baris in f:
            baris = baris.strip()
            if not baris or baris.startswith("#") or "=" not in baris:
                continue
            kunci, nilai = baris.split("=", 1)
            nilai = nilai.split(" #")[0].strip().strip('"').strip("'")
            if kunci.strip() and nilai:
                os.environ.setdefault(kunci.strip(), nilai)
    return True


def daftar_chat_id():
    daftar = [c.strip() for c in os.environ.get("TELEGRAM_CHAT_ID", "").split(",") if c.strip()]
    try:
        for c in baca_state().get("pelanggan", []):
            c = str(c).strip()
            if c and c not in daftar:
                daftar.append(c)
    except Exception:
        pass
    return daftar


def target_whatsapp():
    return os.environ.get("WHATSAPP_TARGET", "").strip()


def saluran_terkonfigurasi():
    return {
        "Telegram": bool(os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() and daftar_chat_id()),
        "WhatsApp": bool(os.environ.get("FONNTE_TOKEN", "").strip() and target_whatsapp()),
    }


def _bersihkan(teks, *rahasia):
    """Ganti token dengan *** supaya tidak bocor ke layar atau berkas riwayat."""
    for r in rahasia:
        if r:
            teks = teks.replace(r, "***")
    return teks


# ─── 2. Pengiriman ────────────────────────────────────────────────────────────
def kirim_telegram(pesan):
    token = os.environ["TELEGRAM_BOT_TOKEN"].strip()
    hasil = []
    for chat_id in daftar_chat_id():
        try:
            r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                              data={"chat_id": chat_id, "text": pesan, "disable_web_page_preview": "true"},
                              timeout=20)
            try:
                data = r.json()
            except Exception:
                data = {}
            if r.status_code == 200 and data.get("ok", True):
                hasil.append(("Telegram", chat_id, True, "ok"))
            else:
                detail = data.get("description") or r.text[:120]
                hasil.append(("Telegram", chat_id, False, _bersihkan(f"HTTP {r.status_code}: {detail}", token)))
        except Exception as e:
            hasil.append(("Telegram", chat_id, False, _bersihkan(f"{type(e).__name__}: {e}", token)))
    return hasil


def kirim_whatsapp(pesan):
    """Lewat Fonnte (layanan pihak ketiga). Token dikirim langsung di header Authorization."""
    token = os.environ["FONNTE_TOKEN"].strip()
    target = target_whatsapp()
    try:
        r = requests.post("https://api.fonnte.com/send", headers={"Authorization": token},
                          data={"target": target, "message": pesan}, timeout=20)
        try:
            data = r.json()
        except Exception:
            data = {}
        if r.status_code == 200 and data.get("status") is True:
            return [("WhatsApp", target, True, "ok")]
        detail = data.get("reason") or r.text[:120]
        return [("WhatsApp", target, False, _bersihkan(f"HTTP {r.status_code}: {detail}", token))]
    except Exception as e:
        return [("WhatsApp", target, False, _bersihkan(f"{type(e).__name__}: {e}", token))]


def kirim_semua(pesan):
    """Kirim ke semua saluran yang sudah diatur. Hasil: daftar (saluran, tujuan, berhasil, detail)."""
    aktif = saluran_terkonfigurasi()
    hasil = []
    if aktif["Telegram"]:
        hasil += kirim_telegram(pesan)
    if aktif["WhatsApp"]:
        hasil += kirim_whatsapp(pesan)
    return hasil


def ringkas_hasil(hasil):
    """(ada_yang_berhasil, teks ringkas) dari hasil kirim_semua()."""
    if not hasil:
        return False, "Tidak ada saluran yang diatur."
    per_saluran = {}
    for saluran, _, ok, detail in hasil:
        per_saluran.setdefault(saluran, []).append((ok, detail))
    bagian = []
    for saluran, daftar in per_saluran.items():
        berhasil = sum(1 for ok, _ in daftar if ok)
        if berhasil == len(daftar):
            bagian.append(f"{saluran}: {berhasil}/{len(daftar)} terkirim")
        else:
            galat = next(d for ok, d in daftar if not ok)
            bagian.append(f"{saluran}: {berhasil}/{len(daftar)} terkirim ({galat})")
    return any(ok for _, _, ok, _ in hasil), "; ".join(bagian)


# ─── 3. Isi pesan ─────────────────────────────────────────────────────────────
def _tanggal(t):
    t = pd.Timestamp(t)
    return f"{t.day} {BULAN_ID[t.month - 1]} {t.year} {t:%H:%M}"


def pesan_uji():
    return (f"🔔 Pesan uji notifikasi cuaca {konfig.NAMA_LOKASI}\n"
            "Jika kamu membaca ini, saluran notifikasi sudah terhubung.")


def _persen_kategori(r):
    """Persen tiap kategori cuaca (jumlah 100) untuk satu baris prakiraan, atau None bila belum ada model."""
    if not hasattr(r, "p_cerah"):
        return None
    return cuaca.persen_bulat([getattr(r, f"p_{k}") for k, _, _ in cuaca.KELAS])


def _baris_jam(r):
    persen = _persen_kategori(r)
    if persen is None:
        kondisi, hujan = "", round(r.peluang_hujan * 100)
    else:
        ikon, nama = cuaca.kondisi(persen)
        kondisi, hujan = f" {ikon} {nama}", sum(persen[cuaca.N_KERING:])
    return f"{r.waktu:%H:%M}{kondisi} | hujan {hujan}% | {r.suhu:.0f}°C"


def _saran(level):
    return {"Siaga": "Saran: tunda kegiatan luar ruang bila bisa, amankan jemuran, waspadai genangan.",
            "Waspada": "Saran: bawa payung atau jas hujan dan pantau pembaruan berikutnya.",
            "Aman": "Saran: kegiatan luar ruang bisa berjalan seperti biasa."}[level]


def susun_pesan(jenis, status, pr, ambang_mm, sekarang):
    """jenis: naik | pengingat | aman | pratinjau | demo"""
    level = status["level"]
    jendela = list(pr.iloc[:status["jendela"]].itertuples())
    puncak = max(jendela, key=lambda r: r.peluang_hujan)
    persen = _persen_kategori(puncak)
    hujan = sum(persen[cuaca.N_KERING:]) if persen else round(puncak.peluang_hujan * 100)
    jam = f"{puncak.waktu:%H:%M}"

    if jenis == "aman":
        kepala = f"✅ KEMBALI AMAN — {konfig.NAMA_LOKASI}"
        isi = f"Peluang hujan {status['jendela']} jam ke depan sudah rendah."
    else:
        awalan = {"naik": "", "pengingat": "(Pengingat) ", "pratinjau": "(Pratinjau) ",
                  "demo": "[UJI COBA, BUKAN PERINGATAN NYATA] "}[jenis]
        ikon = {"Aman": "✅ AMAN", "Waspada": "⚠️ WASPADA", "Siaga": "🚨 SIAGA"}[level]
        kepala = f"{awalan}{ikon} — {konfig.NAMA_LOKASI}"
        isi = f"Peluang hujan tertinggi sekitar {jam} WIB ({status['jam_ke_depan']} jam lagi)."

    bagian = [kepala, isi, "",
              f"Pukul {jam} (peluang hujan tertinggi per jam):",
              f"🌧️ Hujan (≥ {ambang_mm:g} mm/jam): {hujan}%",
              f"🌤️ Tidak hujan berarti: {100 - hujan}%"]
    if persen:
        bagian += ["", "Rincian 100%:"]
        bagian += [f"{ikon} {nama}: {n}%" for (_, nama, ikon), n in zip(cuaca.KELAS, persen)]
    bagian += ["", f"Perkiraan {status['jendela']} jam ke depan:"]
    bagian += [_baris_jam(r) for r in jendela]
    suhu = [r.suhu for r in jendela]
    rentang = f"{min(suhu):.0f}–{max(suhu):.0f}" if round(min(suhu)) != round(max(suhu)) else f"{suhu[0]:.0f}"
    bagian += ["", f"🌡️ Suhu {rentang}°C",
               f"💧 Kelembapan rata-rata {sum(r.kelembaban for r in jendela) / len(jendela):.0f}%",
               f"💨 Angin hingga {max(r.kec_angin for r in jendela) * 3.6:.0f} km/jam",
               "", _saran("Aman" if jenis == "aman" else level),
               "",
               f"Status: Waspada bila peluang hujan ≥ {konfig.PELUANG_WASPADA:.0%}, "
               f"Siaga bila ≥ {konfig.PELUANG_SIAGA:.0%}.",
               "Prakiraan statistik dari data 24 jam terakhir, bukan peringatan resmi BMKG.",
               f"Diperbarui: {_tanggal(sekarang)} WIB"]
    return "\n".join(bagian)


# ─── 4. Keputusan kirim atau tidak (fungsi murni, mudah diuji) ───────────────
def putuskan(state, level, sekarang):
    """
    Return (kirim, jenis, alasan, state_baru).
      - status naik (Aman->Waspada/Siaga, atau Waspada->Siaga): kirim segera
      - status tetap menyala: pengingat paling cepat tiap COOLDOWN_PENGINGAT_MENIT
      - status turun tapi masih menyala: tidak dikirim
      - kembali Aman: kirim "kembali aman" setelah CEK_AMAN_BERTURUT kali cek berturut-turut
    state_baru dihitung dengan anggapan pengiriman berhasil; pemanggil yang memutuskan memakainya.
    """
    s = dict(state)
    sebelum = s.get("level", "Aman")
    rn, rs = URUT_LEVEL[level], URUT_LEVEL[sebelum]
    kirim, jenis, alasan = False, None, ""

    if rn > 0:
        s["aman_berturut"] = 0
        if rs == 0:
            kirim, jenis, alasan = True, "naik", f"naik dari Aman ke {level}"
        elif rn > rs:
            kirim, jenis, alasan = True, "naik", f"meningkat dari {sebelum} ke {level}"
        elif rn < rs:
            s["level"] = level
            alasan = f"turun dari {sebelum} ke {level} (tidak dikirim)"
        else:
            terakhir = s.get("terakhir_kirim")
            lewat = (sekarang - pd.Timestamp(terakhir)).total_seconds() / 60 if terakhir else None
            if lewat is None or lewat >= konfig.COOLDOWN_PENGINGAT_MENIT:
                kirim, jenis, alasan = True, "pengingat", f"masih {level} (pengingat)"
            else:
                alasan = f"masih {level}, dalam masa jeda ({lewat:.0f}/{konfig.COOLDOWN_PENGINGAT_MENIT} menit)"
    else:
        if rs > 0:
            s["aman_berturut"] = s.get("aman_berturut", 0) + 1
            if s["aman_berturut"] >= konfig.CEK_AMAN_BERTURUT:
                s["level"], s["aman_berturut"] = "Aman", 0
                if konfig.KIRIM_PESAN_KEMBALI_AMAN:
                    kirim, jenis, alasan = True, "aman", "kembali aman"
                else:
                    alasan = "kembali aman (pesan dimatikan)"
            else:
                alasan = f"menunggu konfirmasi aman ({s['aman_berturut']}/{konfig.CEK_AMAN_BERTURUT})"
        else:
            alasan = "aman"

    if kirim:
        s["level"] = "Aman" if jenis == "aman" else level
        s["terakhir_kirim"] = sekarang.isoformat()
    return kirim, jenis, alasan, s


# ─── 5. Status dan riwayat (berkas) ───────────────────────────────────────────
STATE_AWAL = {"level": "Aman", "terakhir_kirim": None, "aman_berturut": 0}


def baca_state():
    if os.path.exists(konfig.FILE_STATE):
        try:
            with open(konfig.FILE_STATE, encoding="utf-8") as f:
                return {**STATE_AWAL, **json.load(f)}
        except Exception:
            pass
    return dict(STATE_AWAL)


def simpan_state(state):
    os.makedirs(os.path.dirname(konfig.FILE_STATE) or ".", exist_ok=True)
    with open(konfig.FILE_STATE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


PERINTAH_BOT = [
    ("start", "Daftar dan mulai menerima peringatan"),
    ("status", "Status peringatan terakhir"),
    ("simulasi", "Simulasi prakiraan sekarang (tanpa mengirim peringatan)"),
    ("prakiraan", "Sama dengan /simulasi"),
    ("uji", "Kirim pesan uji"),
    ("bantuan", "Daftar perintah"),
]


def _kirim_ke(chat_id, pesan):
    """Kirim satu pesan ke satu chat tertentu (balasan perintah)."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data={"chat_id": str(chat_id), "text": pesan, "disable_web_page_preview": "true"},
                          timeout=20)
        return r.status_code == 200
    except Exception:
        return False


def atur_menu_bot():
    """Daftarkan daftar perintah agar muncul di menu Telegram."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{token}/setMyCommands",
                      json={"commands": [{"command": c, "description": d} for c, d in PERINTAH_BOT]},
                      timeout=20)
    except Exception:
        pass


def _teks_bantuan():
    return "Perintah yang tersedia:\n" + "\n".join(f"/{c} — {d}" for c, d in PERINTAH_BOT)


def _teks_status():
    state = baca_state()
    teks = f"Status peringatan tersimpan: {state.get('level', 'Aman')}."
    rw = baca_riwayat()
    if rw is not None and len(rw):
        r = rw.iloc[-1]
        try:
            waktu = _tanggal(r["waktu_cek"])
        except Exception:
            waktu = str(r["waktu_cek"])
        try:
            peluang = f"{float(r['peluang_maks']) * 100:.0f}%"
        except Exception:
            peluang = "-"
        teks += f"\nPengecekan terakhir: {waktu} WIB — {r['level']}"
        if peluang != "-":
            teks += f" (peluang hujan {peluang})"
    else:
        teks += "\nBelum ada riwayat pengecekan."
    return teks


def _teks_simulasi():
    if not prakiraan.model_tersedia():
        return "Model prakiraan belum ada."
    try:
        model = prakiraan.muat_model()
        meta = model["meta"]
        live = prakiraan.ambil_data_terkini(meta["variabel"])
        pr = prakiraan.prakirakan(model, live["riwayat"])
        status = prakiraan.tentukan_status(pr)
        return susun_pesan("pratinjau", status, pr, meta["ambang_hujan_mm"], live["sekarang"])
    except Exception as e:
        return f"Gagal membuat simulasi: {type(e).__name__}: {e}"


def _balasan_perintah(perintah):
    if perintah in ("start", "mulai"):
        return "Halo! Anda terdaftar menerima peringatan dini hujan Semarang.\n\n" + _teks_bantuan()
    if perintah in ("bantuan", "help", "menu"):
        return _teks_bantuan()
    if perintah == "status":
        return _teks_status()
    if perintah == "uji":
        return pesan_uji()
    if perintah in ("simulasi", "prakiraan", "cuaca"):
        return _teks_simulasi()
    return None


def proses_update(u):
    """Proses satu objek update Telegram (dari polling atau webhook): daftar pelanggan baru & balas perintah.
    Mengembalikan (chat_id, baru)."""
    state = baca_state()
    try:
        offset = int(state.get("update_offset") or 0)
    except Exception:
        offset = 0
    uid = u.get("update_id")
    if isinstance(uid, int) and uid < offset:
        return None, False                     # duplikat/retry webhook
    m = None
    for kunci in ("message", "edited_message", "channel_post", "my_chat_member"):
        m = u.get(kunci)
        if m:
            break
    if not m or "chat" not in m:
        return None, False
    chat_id = str(m["chat"]["id"])
    pelanggan = [str(x) for x in state.get("pelanggan", [])]
    baru = chat_id not in pelanggan
    if baru:
        pelanggan.append(chat_id)
        state["pelanggan"] = pelanggan
    if isinstance(uid, int) and uid >= offset:
        state["update_offset"] = uid + 1
    simpan_state(state)
    teks = (m.get("text") or "").strip()
    perintah = None
    if teks.startswith("/"):
        perintah = teks.split()[0].split("@", 1)[0][1:].lower()
    if perintah:
        balasan = _balasan_perintah(perintah)
        if balasan is None:
            balasan = f"Perintah /{perintah} tidak dikenal.\n\n" + _teks_bantuan()
        _kirim_ke(chat_id, balasan)
    elif baru:
        _kirim_ke(chat_id, "Halo! Anda terdaftar menerima peringatan dini hujan Semarang.\n\n" + _teks_bantuan())
    return chat_id, baru


def proses_perintah():
    """Ambil pesan Telegram yang masuk (polling getUpdates), daftarkan pengirim baru, dan balas perintah.
    Tidak berjalan bila webhook Telegram aktif (pakai --update-json dari webhook).
    Mengembalikan daftar chat ID pelanggan baru."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        return []
    atur_menu_bot()
    state = baca_state()
    try:
        offset = int(state.get("update_offset") or 0)
    except Exception:
        offset = 0
    params = {"limit": 100, "timeout": 0}
    if offset:
        params["offset"] = offset
    try:
        r = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", params=params, timeout=20)
        data = r.json()
    except Exception:
        return []
    if not data.get("ok", False):
        return []
    baru = []
    for u in data.get("result", []):
        chat_id, baru_chat = proses_update(u)
        if baru_chat and chat_id:
            baru.append(chat_id)
    return baru


def catat_riwayat(baris):
    os.makedirs(os.path.dirname(konfig.FILE_RIWAYAT) or ".", exist_ok=True)
    pd.DataFrame([baris], columns=KOLOM_RIWAYAT).to_csv(
        konfig.FILE_RIWAYAT, mode="a", header=not os.path.exists(konfig.FILE_RIWAYAT),
        index=False, encoding="utf-8")


def baca_riwayat():
    if not os.path.exists(konfig.FILE_RIWAYAT):
        return None
    rw = pd.read_csv(konfig.FILE_RIWAYAT, parse_dates=["waktu_cek"])
    rw["dikirim"] = rw["dikirim"].astype(str).str.lower().eq("true")
    for kolom in ("alasan", "saluran", "hasil_kirim", "waktu_puncak"):
        rw[kolom] = rw[kolom].fillna("")
    return rw


def tambah_verifikasi(rw, riwayat_cuaca, jendela, ambang_mm):
    """Untuk tiap pengecekan: benarkah hujan >= ambang terjadi dalam `jendela` jam sesudahnya?
    'Ya' / 'Tidak' / '-' (belum bisa dinilai, atau di luar rentang data yang tersedia)."""
    seri = riwayat_cuaca.set_index("datetime")["curah_hujan"]
    awal, akhir = seri.index.min(), seri.index.max()
    hasil = []
    for t in rw["waktu_cek"]:
        t = pd.Timestamp(t)
        if t < awal or t + pd.Timedelta(hours=jendela) > akhir:
            hasil.append("-")
            continue
        potong = seri[(seri.index > t) & (seri.index <= t + pd.Timedelta(hours=jendela))]
        hasil.append("Ya" if potong.max() >= ambang_mm else "Tidak")
    return hasil


# ─── 6. Satu kali pengecekan ──────────────────────────────────────────────────
def periksa_dan_kirim(simulasi=False, demo=None):
    """Cek status, putuskan, kirim bila perlu, catat. Mengembalikan baris riwayat (dict)."""
    model = prakiraan.muat_model()
    meta = model["meta"]
    try:
        live = prakiraan.ambil_data_terkini(meta["variabel"])
    except Exception as e:
        galat = f"data gagal: {type(e).__name__}: {e}"[:200]
        baris = {"waktu_cek": prakiraan.waktu_sekarang().isoformat(), "level": "GAGAL", "peluang_maks": "",
                 "waktu_puncak": "", "jam_ke_depan": "", "dikirim": False, "alasan": galat,
                 "saluran": "", "hasil_kirim": ""}
        if not simulasi:
            catat_riwayat(baris)
        print(f"[GAGAL] Tidak bisa mengambil data terbaru: {galat}")
        return baris

    pr = prakiraan.prakirakan(model, live["riwayat"])
    status = prakiraan.tentukan_status(pr)
    sekarang, ambang = live["sekarang"], meta["ambang_hujan_mm"]
    if demo:
        status = {**status, "level": demo}

    if not simulasi:
        baru = proses_perintah()
        if baru:
            print(f"Pelanggan Telegram baru terdaftar: {', '.join(baru)}")

    state = baca_state()
    if demo:
        kirim, jenis, alasan, state_baru = True, "demo", f"demo {demo} (uji coba)", state
    else:
        kirim, jenis, alasan, state_baru = putuskan(state, status["level"], sekarang)

    saluran_txt, hasil_txt, dikirim = "", "", False
    pesan = susun_pesan(jenis, status, pr, ambang, sekarang) if kirim else None
    state_akhir = state_baru
    if kirim:
        if simulasi:
            hasil_txt = "simulasi (tidak dikirim)"
        elif not any(saluran_terkonfigurasi().values()):
            hasil_txt = "tidak ada saluran yang diatur (pesan tidak dikirim)"
        else:
            hasil = kirim_semua(pesan)
            dikirim, hasil_txt = ringkas_hasil(hasil)
            saluran_txt = ",".join(sorted({h[0] for h in hasil}))
            if not dikirim and not demo:
                state_akhir = state          # gagal terkirim: jangan maju, coba lagi pada pengecekan berikutnya

    baris = {"waktu_cek": sekarang.isoformat(), "level": status["level"],
             "peluang_maks": round(status["peluang_maks"], 4), "waktu_puncak": status["waktu_puncak"],
             "jam_ke_depan": status["jam_ke_depan"], "dikirim": dikirim, "alasan": alasan,
             "saluran": saluran_txt, "hasil_kirim": hasil_txt}

    ringkas = (f"[{_tanggal(sekarang)}] status {status['level']} (peluang {status['peluang_maks'] * 100:.0f}%) | "
               f"{alasan}" + (f" | {hasil_txt}" if hasil_txt else ""))
    print(ringkas)
    if simulasi and pesan:
        print("\n----- pesan yang akan dikirim -----\n" + pesan + "\n-----------------------------------")
    if not simulasi:
        if not demo:
            simpan_state(state_akhir)
        catat_riwayat(baris)
    return baris


def jalankan_loop(simulasi=False):
    print(f"Mode loop: cek tiap {konfig.INTERVAL_CEK_MENIT} menit. Tekan Ctrl+C untuk berhenti.")
    try:
        while True:
            try:
                periksa_dan_kirim(simulasi=simulasi)
            except Exception as e:
                print(f"[GALAT] {type(e).__name__}: {e}")
            time.sleep(konfig.INTERVAL_CEK_MENIT * 60)
    except KeyboardInterrupt:
        print("\nDihentikan.")


def jalankan_bot(poll_detik=2):
    """Bot interaktif: balas perintah Telegram dalam ~poll_detik detik + cek peringatan berkala."""
    print(f"Mode bot: memproses perintah Telegram tiap {poll_detik} detik dan cek peringatan "
          f"tiap {konfig.INTERVAL_CEK_MENIT} menit. Tekan Ctrl+C untuk berhenti.")
    terakhir_cek = 0.0
    try:
        while True:
            try:
                baru = proses_perintah()
                if baru:
                    print(f"Pelanggan Telegram baru terdaftar: {', '.join(baru)}")
            except Exception as e:
                print(f"[GALAT perintah] {type(e).__name__}: {e}")
            if time.time() - terakhir_cek >= konfig.INTERVAL_CEK_MENIT * 60:
                try:
                    periksa_dan_kirim()
                except Exception as e:
                    print(f"[GALAT cek] {type(e).__name__}: {e}")
                terakhir_cek = time.time()
            time.sleep(poll_detik)
    except KeyboardInterrupt:
        print("\nDihentikan.")


# ─── 7. Perintah bantu ────────────────────────────────────────────────────────
def cari_chat_id():
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        print("TELEGRAM_BOT_TOKEN belum diisi di .env. Lihat PETUNJUK_NOTIFIKASI.md.")
        return
    try:
        r = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", timeout=20)
        data = r.json()
    except Exception as e:
        print("Gagal menghubungi Telegram:", _bersihkan(f"{type(e).__name__}: {e}", token))
        return
    if not data.get("ok", False):
        print("Telegram menolak:", _bersihkan(str(data.get("description", r.text[:120])), token))
        return
    ditemukan = {}
    for u in data.get("result", []):
        for kunci in ("message", "edited_message", "channel_post", "my_chat_member"):
            m = u.get(kunci)
            if m and "chat" in m:
                c = m["chat"]
                ditemukan[c["id"]] = c.get("title") or c.get("first_name") or c.get("username") or "(tanpa nama)"
    if not ditemukan:
        print("Belum ada chat. Buka bot-mu di Telegram, tekan Start atau kirim pesan apa saja, lalu jalankan lagi.")
        return
    print("ID chat yang ditemukan (salin angkanya ke TELEGRAM_CHAT_ID di .env):")
    for cid, nama in ditemukan.items():
        print(f"  {cid}   <- {nama}")


def tampilkan_status():
    print("Saluran:", {k: ("aktif" if v else "belum diatur") for k, v in saluran_terkonfigurasi().items()})
    print("Status tersimpan:", baca_state())
    rw = baca_riwayat()
    if rw is None:
        print("Riwayat: belum ada.")
    else:
        print(f"Riwayat: {len(rw)} pengecekan, {int(rw['dikirim'].sum())} pesan terkirim. 5 terakhir:")
        print(rw.tail(5)[["waktu_cek", "level", "peluang_maks", "dikirim", "alasan"]].to_string(index=False))


def main():
    os.chdir(FOLDER_PROYEK)                     # supaya berjalan dari mana pun (mis. Task Scheduler)
    muat_env()
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    p = argparse.ArgumentParser(description="Notifikasi peringatan dini hujan")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--sekali", action="store_true", help="cek sekali lalu selesai (bawaan)")
    g.add_argument("--loop", action="store_true", help="cek terus-menerus")
    g.add_argument("--bot", action="store_true", help="bot interaktif: balas perintah Telegram + cek berkala")
    g.add_argument("--uji", action="store_true", help="kirim pesan uji")
    g.add_argument("--demo", choices=["Waspada", "Siaga"], help="kirim contoh pesan peringatan berlabel UJI COBA")
    g.add_argument("--cari-chat-id", action="store_true", help="cari ID chat Telegram")
    g.add_argument("--status", action="store_true", help="tampilkan status dan riwayat singkat")
    g.add_argument("--perintah", action="store_true", help="proses perintah Telegram yang masuk (tanpa cek cuaca)")
    p.add_argument("--update-json", nargs="?", const="-",
                   help="proses satu update Telegram dari JSON (atau env TELEGRAM_UPDATE bila '-')")
    p.add_argument("--simulasi", action="store_true", help="tampilkan saja, tanpa mengirim dan tanpa mencatat")
    a = p.parse_args()

    if a.update_json:
        sumber = os.environ.get("TELEGRAM_UPDATE", "") if a.update_json == "-" else a.update_json
        try:
            u = json.loads(sumber)
        except Exception as e:
            print(f"JSON update tidak valid: {e}")
            return
        chat_id, baru = proses_update(u)
        print(f"Update diproses. chat={chat_id or '-'} pelanggan_baru={'ya' if baru else 'tidak'}")
        return

    if a.cari_chat_id:
        return cari_chat_id()
    if a.status:
        return tampilkan_status()
    if a.uji:
        hasil = kirim_semua(pesan_uji())
        print(ringkas_hasil(hasil)[1])
        return
    if a.perintah:
        baru = proses_perintah()
        print(f"Perintah diproses. Pelanggan baru: {', '.join(baru) if baru else '-'}")
        return
    if not prakiraan.model_tersedia():
        print("Model belum ada. Jalankan python latih_final.py lebih dulu (atau ekstrak models/final).")
        return
    if a.bot:
        return jalankan_bot()
    if a.loop:
        return jalankan_loop(simulasi=a.simulasi)
    periksa_dan_kirim(simulasi=a.simulasi, demo=a.demo)


if __name__ == "__main__":
    main()
