"""
konfig.py
=========
Pengaturan dashboard dan peringatan. Ubah angka di sini, tidak perlu menyentuh kode lain.

PENTING: ambang peringatan di bawah adalah NILAI CONTOH. Ganti setelah mitra menentukan
berapa curah hujan yang berbahaya bagi mereka dan seberapa dini mereka ingin diperingatkan.
"""

# ─── Lokasi (titik grid yang sama dengan data latih) ──────────────────────────
LATITUDE  = -6.9667
LONGITUDE = 110.4167
TIMEZONE  = "Asia/Jakarta"

# ─── Prakiraan ────────────────────────────────────────────────────────────────
HORIZON_MAKS    = 24      # prakiraan sampai berapa jam ke depan
AMBANG_HUJAN_MM = 1.0     # sebuah jam dihitung "hujan nyata" bila curah hujan >= ini (mm/jam)

# ─── Kategori cuaca (setelah mengubah, jalankan: python latih_cuaca.py) ───────
BATAS_GERIMIS_MM      = 0.1     # 0,1 sampai < 1 mm/jam  -> gerimis
BATAS_HUJAN_LEBAT_MM  = 5.0     # >= 5 mm/jam -> hujan sedang-lebat (1 sampai < 5 = hujan ringan)
BATAS_BERAWAN_PERSEN  = 30      # tanpa hujan: awan >= ini -> berawan, di bawahnya -> cerah

# ─── Peringatan dini (NILAI CONTOH) ───────────────────────────────────────────
# Peluang hasil model untuk kejadian langka (hujan >= 1 mm/jam) jarang sekali tinggi, jadi ambangnya kecil.
# Nilai awal ini dipilih dengan melihat results/final_peringatan_kebijakan.csv (presisi & recall aturan
# peringatan) pada data uji. Karena dipilih dari data uji, anggap sebagai titik awal, lalu sesuaikan
# bersama mitra. Setelah mengubah angka, jalankan: python evaluasi_peringatan.py
JENDELA_PERINGATAN_JAM = 6      # peringatan melihat berapa jam ke depan
PELUANG_WASPADA        = 0.15   # peluang hujan >= ini  -> status WASPADA
PELUANG_SIAGA          = 0.30   # peluang hujan >= ini  -> status SIAGA

# ─── Lokasi berkas ────────────────────────────────────────────────────────────
FOLDER_MODEL = "models/final"
FOLDER_HASIL = "results"
CSV_DATA     = "data/cuaca_semarang.csv"

# ─── Notifikasi ───────────────────────────────────────────────────────────────
NAMA_LOKASI              = "Semarang"
COOLDOWN_PENGINGAT_MENIT = 180     # selama peringatan masih menyala, pengingat dikirim paling cepat tiap ini
CEK_AMAN_BERTURUT        = 2       # berapa kali cek berturut-turut "Aman" sebelum dianggap sudah aman
KIRIM_PESAN_KEMBALI_AMAN = True    # kirim pesan "kembali aman" setelah peringatan berakhir
INTERVAL_CEK_MENIT       = 60      # jeda antar pengecekan pada mode --loop
FILE_RIWAYAT = "data/riwayat_peringatan.csv"
FILE_STATE   = "data/status_notifikasi.json"
