"""
dashboard.py
============
Dashboard Prakiraan Cuaca Semarang
Streamlit + Plotly. Prakiraan 24 jam, peluang hujan tiap jam, peringatan dini, analitik, evaluasi model.

Halaman:
  🌦️ Prakiraan             — kondisi sekarang, prakiraan 24 jam, peluang hujan, status peringatan   (mitra)
  ⚠️ Peringatan Dini        — status, linimasa per jam, aturan, keandalan, notifikasi, riwayat       (mitra)
  📈 Analisis Data          — pola musiman, korelasi, distribusi (dipertahankan dari versi lama)
  🤖 Evaluasi Model         — perbandingan model, akurasi per jam, kalibrasi, validasi BMKG, fitur   (dosen)
  ℹ️ Metodologi & Batasan   — sumber data, fitur, keterbatasan                                       (dosen)

Cara jalankan (dari folder proyek, venv aktif):
    python latih_final.py          # sekali saja, untuk membuat model
    python -m streamlit run dashboard.py
"""

import inspect
import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import cuaca
import konfig
import notifikasi
import prakiraan

notifikasi.muat_env()          # baca .env (token Telegram dsb.) bila ada

# Streamlit versi baru memakai width="stretch", versi lama use_container_width=True
LEBAR = ({"width": "stretch"} if "width" in inspect.signature(st.plotly_chart).parameters
         else {"use_container_width": True})

# ─── Page config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Cuaca Semarang",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────

st.markdown("""
<style>
  /* Font */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0f2027, #203a43, #2c5364);
  }
  section[data-testid="stSidebar"] * { color: #e8f4f8 !important; }
  section[data-testid="stSidebar"] .stRadio label { 
    font-size: 0.95rem; padding: 4px 0; 
  }

  /* Metric cards */
  .metric-card {
    background: linear-gradient(135deg, #1a3a4a 0%, #0d2535 100%);
    border: 1px solid rgba(100, 200, 255, 0.15);
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
  }
  .metric-label { font-size: 0.78rem; color: #7db8cc; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 4px; }
  .metric-value { font-size: 2.2rem; font-weight: 700; color: #e8f4f8; line-height: 1; }
  .metric-unit  { font-size: 0.85rem; color: #7db8cc; margin-top: 2px; }

  /* Section headers */
  .section-title {
    font-size: 1.15rem; font-weight: 600; color: #c8e6f0;
    border-left: 3px solid #38b2d8; padding-left: 10px;
    margin: 8px 0 16px 0;
  }

  /* Badge label cuaca */
  .badge-cerah       { background:#1a4a1a; color:#6fd86f; padding:3px 10px; border-radius:20px; font-size:0.82rem; font-weight:600; }
  .badge-berawan     { background:#2a2a4a; color:#8888ff; padding:3px 10px; border-radius:20px; font-size:0.82rem; font-weight:600; }
  .badge-hujanringan { background:#1a3a4a; color:#50c8e8; padding:3px 10px; border-radius:20px; font-size:0.82rem; font-weight:600; }
  .badge-hujanberat  { background:#3a1a1a; color:#ff7777; padding:3px 10px; border-radius:20px; font-size:0.82rem; font-weight:600; }

  /* Divider */
  hr { border-color: rgba(100,200,255,0.1) !important; }
  
  /* Hide default streamlit header */
  #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─── Palette warna konsisten ──────────────────────────────────────────────────

COLORS = {
    "suhu":        "#ff7043",
    "kelembaban":  "#42a5f5",
    "curah_hujan": "#26c6da",
    "kec_angin":   "#66bb6a",
    "bg":          "#0d2535",
    "card":        "#1a3a4a",
    "grid":        "rgba(100,200,255,0.08)",
    "text":        "#c8e6f0",
}

LABEL_COLORS = {
    "Cerah":        "#6fd86f",
    "Berawan":      "#8888ff",
    "Hujan Ringan": "#50c8e8",
    "Hujan Lebat":  "#ff7777",
}

PLOTLY_THEME = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(13,37,53,0.6)",
    font_color=COLORS["text"],
    font_family="Inter",
    xaxis=dict(gridcolor=COLORS["grid"], linecolor=COLORS["grid"]),
    yaxis=dict(gridcolor=COLORS["grid"], linecolor=COLORS["grid"]),
    margin=dict(t=40, b=30, l=10, r=10),
)

BULAN_ID = ["Jan","Feb","Mar","Apr","Mei","Jun","Jul","Agu","Sep","Okt","Nov","Des"]


# ─── Tambahan CSS: status peringatan ─────────────────────────────────────────

st.markdown("""
<style>
  .status-box { border-radius: 14px; padding: 18px 22px; margin: 6px 0 18px 0; border: 1px solid rgba(255,255,255,0.12); }
  .status-aman    { background: rgba(60,160,80,0.18);  border-color: #4caf50; }
  .status-waspada { background: rgba(255,167,38,0.18); border-color: #ffa726; }
  .status-siaga   { background: rgba(244,67,54,0.20);  border-color: #ef5350; }
  .status-judul { font-size: 1.5rem; font-weight: 700; margin-bottom: 4px; }
  .status-isi   { font-size: 1.0rem; color: #dcecf2; }
  .sel-jam { display:inline-block; width: 62px; margin: 2px; padding: 6px 0; border-radius: 8px;
             text-align:center; font-size:0.78rem; color:#fff; }
  .catatan { font-size: 0.82rem; color: #8fb3c2; }
  .strip-cuaca { display:grid; grid-template-columns: repeat(auto-fill, minmax(104px, 1fr)); gap:6px; margin-bottom:8px; }
  .ubin { background:#1a3a4a; color:#e8f4f8; border-radius:10px; padding:8px 4px; text-align:center;
          font-size:0.76rem; border-bottom:4px solid #4caf50; }
  .ubin .ikon { font-size:1.7rem; line-height:1.3; }
  .ubin .nama { min-height:2.6em; font-weight:600; }
</style>
""", unsafe_allow_html=True)

WARNA_LEVEL = {"Aman": "#4caf50", "Waspada": "#ffa726", "Siaga": "#ef5350"}
WARNA_MODEL = {"XGBoost": "#38b2d8", "Naif (nilai terakhir)": "#9e9e9e",
               "Naif harian (jam sama kemarin)": "#c0a060", "Linear Regression": "#ab47bc",
               "LSTM": "#66bb6a"}

# ─── Load data, model, hasil ──────────────────────────────────────────────────

@st.cache_data
def load_data():
    path = konfig.CSV_DATA
    if not os.path.exists(path):
        path = "cuaca_semarang.csv"
    df = pd.read_csv(path, parse_dates=["datetime"])
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    return df


@st.cache_resource
def load_model():
    return prakiraan.muat_model()


@st.cache_data(ttl=600, show_spinner="Mengambil data terbaru dari Open-Meteo…")
def ambil_live(variabel):
    return prakiraan.ambil_data_terkini(list(variabel))


@st.cache_data
def baca_hasil(nama):
    path = os.path.join(konfig.FOLDER_HASIL, nama)
    return pd.read_csv(path) if os.path.exists(path) else None


def baca_json(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def tanggal_id(t):
    t = pd.Timestamp(t)
    return f"{t.day} {BULAN_ID[t.month - 1]} {t.year} {t:%H:%M}"


def label_jam(t):
    return pd.Timestamp(t).strftime("%H:%M")


def kartu(label, nilai, satuan):
    return (f'<div class="metric-card"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{nilai}</div><div class="metric-unit">{satuan}</div></div>')


def kotak_status(s, ambang_mm):
    p = s["peluang_maks"] * 100
    judul = {"Aman": "✅ AMAN", "Waspada": "⚠️ WASPADA", "Siaga": "🚨 SIAGA"}[s["level"]]
    if s["level"] == "Aman":
        isi = (f"Peluang hujan ≥ {ambang_mm:g} mm/jam rendah dalam {s['jendela']} jam ke depan "
               f"(tertinggi {p:.0f}% sekitar {label_jam(s['waktu_puncak'])} WIB).")
    else:
        isi = (f"Peluang hujan ≥ {ambang_mm:g} mm/jam mencapai {p:.0f}% sekitar "
               f"{label_jam(s['waktu_puncak'])} WIB ({s['jam_ke_depan']} jam lagi).")
    return (f'<div class="status-box status-{s["level"].lower()}">'
            f'<div class="status-judul">{judul}</div><div class="status-isi">{isi}</div></div>')


WARNA_CUACA = {"cerah": "#ffd54f", "berawan": "#90a4ae", "gerimis": "#81d4fa",
               "ringan": "#1e88e5", "lebat": "#7e57c2"}


def persen_cuaca(r):
    """Persen tiap kategori cuaca (jumlah 100) untuk satu baris prakiraan."""
    return cuaca.persen_bulat([r[f"p_{k}"] for k, _, _ in cuaca.KELAS])


def tampilkan_cuaca(pr):
    """Cuaca jam berikutnya, ubin cuaca per jam, dan komposisi peluang tiap jam."""
    if "p_cerah" not in pr.columns:
        st.info("Kondisi cuaca (cerah, berawan, hujan) belum tersedia. Jalankan `python latih_cuaca.py`, "
                "lalu tutup dan jalankan ulang dashboard.")
        return
    semua = [persen_cuaca(r) for _, r in pr.iterrows()]

    pertama, p = pr.iloc[0], semua[0]
    ikon, nama = cuaca.kondisi(p)
    st.markdown(f'<div class="section-title">Cuaca pukul {label_jam(pertama["waktu"])} WIB: {ikon} {nama}</div>',
                unsafe_allow_html=True)
    for kol, (_, nama_k, ikon_k), n in zip(st.columns(len(cuaca.KELAS)), cuaca.KELAS, p):
        kol.markdown(kartu(f"{ikon_k} {nama_k}", f"{n}%", "peluang"), unsafe_allow_html=True)

    st.markdown('<div class="section-title">Cuaca per jam, 24 jam ke depan</div>', unsafe_allow_html=True)
    ubin = []
    for (_, r), persen in zip(pr.iterrows(), semua):
        ikon, nama = cuaca.kondisi(persen)
        warna = WARNA_LEVEL[prakiraan.level_dari_peluang(r["peluang_hujan"])]
        ubin.append(f'<div class="ubin" style="border-color:{warna}"><b>{label_jam(r["waktu"])}</b>'
                    f'<div class="ikon">{ikon}</div><div class="nama">{nama}</div>'
                    f'{r["suhu"]:.0f}°C · hujan {sum(persen[cuaca.N_KERING:])}%</div>')
    st.markdown(f'<div class="strip-cuaca">{"".join(ubin)}</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Komposisi peluang cuaca tiap jam (total 100%)</div>',
                unsafe_allow_html=True)
    jam = [label_jam(t) for t in pr["waktu"]]
    fig = go.Figure()
    for i, (kunci, nama_k, _) in enumerate(cuaca.KELAS):
        fig.add_trace(go.Bar(x=jam, y=[s[i] for s in semua], name=nama_k, marker_color=WARNA_CUACA[kunci],
                             hovertemplate="%{x} WIB<br>" + nama_k + " %{y}%<extra></extra>"))
    fig.update_layout(barmode="stack", height=340, yaxis_title="Peluang (%)", yaxis_range=[0, 100],
                      legend=dict(orientation="h", y=1.15), **PLOTLY_THEME)
    st.plotly_chart(fig, **LEBAR)


def muat_prakiraan():
    """Siapkan model + data terkini + prakiraan; hentikan halaman dengan pesan jelas bila gagal."""
    if not prakiraan.model_tersedia():
        st.error("Model prakiraan belum ada. Jalankan `python latih_final.py` lebih dulu "
                 "(perkiraan 15–25 menit), lalu muat ulang halaman ini.")
        st.stop()
    model = load_model()
    try:
        live = ambil_live(tuple(model["meta"]["variabel"]))
    except Exception as e:                                   # jaringan mati, API gangguan, dll.
        st.error("Tidak bisa mengambil data terbaru dari Open-Meteo, sehingga prakiraan belum bisa dibuat.")
        st.caption(f"Detail teknis: {e}")
        st.stop()
    pr = prakiraan.prakirakan(model, live["riwayat"])
    return model, live, pr, prakiraan.tentukan_status(pr)


df = load_data()
model_ok = prakiraan.model_tersedia()

# ─── Sidebar ──────────────────────────────────────────────────────────────────

HALAMAN = ["🌦️ Prakiraan", "⚠️ Peringatan Dini", "📈 Analisis Data",
           "🤖 Evaluasi Model", "ℹ️ Metodologi & Batasan"]

with st.sidebar:
    st.markdown("## 🌦️ Cuaca Semarang")
    st.markdown("*Prakiraan berbasis Machine Learning*")
    st.markdown("---")
    page = st.radio("Navigasi", HALAMAN, label_visibility="collapsed")
    st.markdown("---")

    df_filtered = df
    if page == "📈 Analisis Data":
        st.markdown("**Filter Tanggal**")
        min_date, max_date = df["tanggal"].min().date(), df["tanggal"].max().date()
        date_range = st.date_input("Rentang data", value=(max_date - timedelta(days=30), max_date),
                                   min_value=min_date, max_value=max_date, label_visibility="collapsed")
        if len(date_range) == 2:
            d_start, d_end = date_range
        else:
            d_start, d_end = max_date - timedelta(days=30), max_date
        df_filtered = df[(df["tanggal"] >= pd.Timestamp(d_start)) &
                         (df["tanggal"] <= pd.Timestamp(d_end))].copy()
        st.markdown(f"<small>📅 {len(df_filtered):,} data terpilih<br>🗃️ Total: {len(df):,} jam historis</small>",
                    unsafe_allow_html=True)
    if not model_ok:
        st.warning("Model belum dilatih. Jalankan `python latih_final.py`.")

# ─────────────────────────────────────────────────────────────────────────────
# HALAMAN 1 — PRAKIRAAN
# ─────────────────────────────────────────────────────────────────────────────

if page == "🌦️ Prakiraan":
    st.markdown("# 🌦️ Prakiraan Cuaca Semarang")
    model, live, pr, status = muat_prakiraan()
    meta, riwayat, pembanding, sekarang = model["meta"], live["riwayat"], live["pembanding"], live["sekarang"]
    ambang = meta["ambang_hujan_mm"]

    st.caption(f"Data terakhir: {tanggal_id(sekarang)} WIB · Sumber: Open-Meteo (24 jam terakhir) · "
               f"Model: XGBoost, satu model untuk tiap jam ke depan")
    st.markdown(kotak_status(status, ambang), unsafe_allow_html=True)

    # Kondisi sekarang
    st.markdown('<div class="section-title">Kondisi terakhir</div>', unsafe_allow_html=True)
    sk = riwayat.iloc[-1]
    kartu_list = [("Suhu", f"{sk.suhu:.1f}", "°C"), ("Kelembapan", f"{sk.kelembaban:.0f}", "%"),
                  ("Curah hujan", f"{sk.curah_hujan:.1f}", "mm (jam terakhir)"),
                  ("Angin", f"{sk.kec_angin:.1f}", "m/s")]
    if "tekanan" in riwayat.columns:
        kartu_list.append(("Tekanan", f"{sk.tekanan:.0f}", "hPa"))
    if "tutupan_awan" in riwayat.columns:
        kartu_list.append(("Tutupan awan", f"{sk.tutupan_awan:.0f}", "%"))
    if "tutupan_awan" in riwayat.columns:
        _, nama_kini, ikon_kini = cuaca.KELAS[int(cuaca.beri_label(sk.curah_hujan, sk.tutupan_awan))]
        st.markdown(f"#### {ikon_kini} {nama_kini}")
    for kol, (a, b, c) in zip(st.columns(len(kartu_list)), kartu_list):
        kol.markdown(kartu(a, b, c), unsafe_allow_html=True)

    tampilkan_cuaca(pr)

    # Peluang hujan tiap jam
    st.markdown(f'<div class="section-title">Peluang hujan ≥ {ambang:g} mm/jam, tiap jam</div>',
                unsafe_allow_html=True)
    persen = pr["peluang_hujan"] * 100
    warna = [WARNA_LEVEL[prakiraan.level_dari_peluang(p)] for p in pr["peluang_hujan"]]
    fig_p = go.Figure(go.Bar(x=[label_jam(t) for t in pr["waktu"]], y=persen, marker_color=warna,
                             hovertemplate="%{x} WIB<br>peluang %{y:.0f}%<extra></extra>"))
    for nilai, nama in [(konfig.PELUANG_WASPADA, "Waspada"), (konfig.PELUANG_SIAGA, "Siaga")]:
        fig_p.add_hline(y=nilai * 100, line_dash="dot", line_color=WARNA_LEVEL[nama],
                        annotation_text=nama, annotation_position="top left")
    fig_p.update_layout(height=300, yaxis_title="Peluang (%)", yaxis_range=[0, max(50, persen.max() * 1.25)],
                        **PLOTLY_THEME)
    st.plotly_chart(fig_p, **LEBAR)
    st.markdown('<div class="catatan">Peluang ini dikalibrasi dari data historis. Makin jauh jamnya, makin '
                'mendekati peluang rata-rata musim (lihat halaman Evaluasi Model).</div>', unsafe_allow_html=True)

    # Prakiraan 24 jam
    st.markdown('<div class="section-title">Prakiraan 24 jam ke depan</div>', unsafe_allow_html=True)
    bandingkan = st.checkbox("Tampilkan prakiraan Open-Meteo sebagai pembanding", value=False)
    fig = make_subplots(rows=2, cols=2, vertical_spacing=0.16, horizontal_spacing=0.08,
                        subplot_titles=["Suhu (°C)", "Kelembapan (%)", "Curah hujan (mm/jam)", "Kec. angin (m/s)"])
    hist = riwayat.iloc[-24:]
    for v, r, c in [("suhu", 1, 1), ("kelembaban", 1, 2), ("curah_hujan", 2, 1), ("kec_angin", 2, 2)]:
        pertama = (r == 1 and c == 1)
        fig.add_trace(go.Scatter(x=hist["datetime"], y=hist[v], mode="lines", name="24 jam terakhir (teramati)",
                                 line=dict(color=COLORS[v], width=2), legendgroup="a", showlegend=pertama), row=r, col=c)
        fig.add_trace(go.Scatter(x=pr["waktu"], y=pr[v], mode="lines", name="Prakiraan model",
                                 line=dict(color=COLORS[v], width=2, dash="dash"), legendgroup="b",
                                 showlegend=pertama), row=r, col=c)
        if bandingkan and len(pembanding) and v in pembanding.columns:
            fig.add_trace(go.Scatter(x=pembanding["datetime"], y=pembanding[v], mode="lines", name="Open-Meteo",
                                     line=dict(color="#bdbdbd", width=1.5, dash="dot"), legendgroup="c",
                                     showlegend=pertama), row=r, col=c)
    fig.add_vrect(x0=hist["datetime"].iloc[-1], x1=pr["waktu"].iloc[-1], fillcolor="rgba(56,178,216,0.07)",
                  line_width=0, row="all", col="all")
    fig.update_layout(height=520, legend=dict(orientation="h", y=1.12), **PLOTLY_THEME)
    fig.update_annotations(font_color=COLORS["text"])
    st.plotly_chart(fig, **LEBAR)
    st.markdown('<div class="catatan">Prakiraan curah hujan model cenderung rendah dan halus karena hujan jarang '
                'dan tiba-tiba. Gunakan <b>peluang hujan</b> di atas sebagai indikator utama.</div>',
                unsafe_allow_html=True)

    with st.expander("📋 Tabel per jam"):
        tabel = pr.copy()
        tabel["Jam"] = tabel["waktu"].map(label_jam)
        tabel["Peluang hujan"] = (tabel["peluang_hujan"] * 100).round(0).astype(int).astype(str) + "%"
        tabel["Status"] = tabel["peluang_hujan"].map(prakiraan.level_dari_peluang)
        kolom_cuaca = []
        if "p_cerah" in tabel.columns:                      # ada bila latih_cuaca.py sudah dijalankan
            persen_cuaca = [cuaca.persen_bulat([r[f"p_{k}"] for k, _, _ in cuaca.KELAS]) for _, r in tabel.iterrows()]
            tabel["Kondisi"] = [" ".join(cuaca.kondisi(p)) for p in persen_cuaca]
            for i, (_, nama, _) in enumerate(cuaca.KELAS):
                tabel[nama] = [f"{p[i]}%" for p in persen_cuaca]
            kolom_cuaca = ["Kondisi"] + [nama for _, nama, _ in cuaca.KELAS]
        tabel = tabel.rename(columns={"suhu": "Suhu (°C)", "kelembaban": "Kelembapan (%)",
                                      "curah_hujan": "Hujan (mm/jam)", "kec_angin": "Angin (m/s)",
                                      "jam_ke_depan": "+Jam"})
        st.dataframe(tabel[["Jam", "+Jam", "Suhu (°C)", "Kelembapan (%)", "Hujan (mm/jam)", "Angin (m/s)",
                            "Peluang hujan", "Status"] + kolom_cuaca].round(2), hide_index=True)

    with st.expander("🔍 Seberapa tepat model ini? Uji pada 24 jam terakhir"):
        pilihan = [h for h in (1, 3, 6, 12) if h <= meta["horizon_maks"]]
        h_bt = st.selectbox("Prediksi dibuat berapa jam sebelumnya?", pilihan,
                            index=pilihan.index(3) if 3 in pilihan else 0)
        bt = prakiraan.backtest(model, riwayat, h=h_bt)
        if len(bt) == 0:
            st.info("Data riwayat belum cukup untuk uji ini.")
        else:
            fig_b = go.Figure()
            fig_b.add_trace(go.Scatter(x=bt["waktu"], y=bt["nyata_suhu"], name="Suhu sebenarnya",
                                       line=dict(color=COLORS["suhu"], width=2)))
            fig_b.add_trace(go.Scatter(x=bt["waktu"], y=bt["pred_suhu"], name=f"Prediksi {h_bt} jam sebelumnya",
                                       line=dict(color=COLORS["suhu"], width=2, dash="dash")))
            fig_b.update_layout(height=280, yaxis_title="Suhu (°C)", legend=dict(orientation="h", y=1.15),
                                **PLOTLY_THEME)
            st.plotly_chart(fig_b, **LEBAR)
            mae_s = (bt["pred_suhu"] - bt["nyata_suhu"]).abs().mean()
            mae_k = (bt["pred_kelembaban"] - bt["nyata_kelembaban"]).abs().mean()
            n_hujan = int(bt["nyata_hujan"].sum())
            teks = (f"Galat rata-rata: suhu {mae_s:.2f} °C, kelembapan {mae_k:.1f} poin %. "
                    f"Jam hujan ≥ {ambang:g} mm dalam 24 jam ini: {n_hujan}.")
            if n_hujan:
                teks += (f" Rata-rata peluang yang diberikan model pada jam-jam itu: "
                         f"{bt.loc[bt['nyata_hujan'] == 1, 'pred_peluang_hujan'].mean() * 100:.0f}%.")
            st.caption(teks)

    st.markdown('<div class="catatan">⚠️ Prakiraan statistik dari riwayat 24 jam terakhir. Akurasi menurun untuk '
                'jam-jam jauh. Bukan pengganti peringatan resmi BMKG.</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# HALAMAN 2 — PERINGATAN DINI
# ─────────────────────────────────────────────────────────────────────────────

elif page == "⚠️ Peringatan Dini":
    st.markdown("# ⚠️ Peringatan Dini Hujan")
    model, live, pr, status = muat_prakiraan()
    meta = model["meta"]
    ambang = meta["ambang_hujan_mm"]
    st.caption(f"Diperbarui: {tanggal_id(live['sekarang'])} WIB")
    st.markdown(kotak_status(status, ambang), unsafe_allow_html=True)

    st.markdown('<div class="section-title">Linimasa 24 jam ke depan</div>', unsafe_allow_html=True)
    sel = "".join(
        f'<div class="sel-jam" style="background:{WARNA_LEVEL[prakiraan.level_dari_peluang(r.peluang_hujan)]}">'
        f'{label_jam(r.waktu)}<br>'
        + (cuaca.kondisi(persen_cuaca(pr.iloc[i]))[0] + "<br>" if "p_cerah" in pr.columns else "")
        + f'<b>{r.peluang_hujan * 100:.0f}%</b></div>' for i, r in enumerate(pr.itertuples()))
    st.markdown(sel, unsafe_allow_html=True)
    st.markdown('<div class="catatan">Hijau = Aman, oranye = Waspada, merah = Siaga. Angka = peluang hujan '
                f'≥ {ambang:g} mm/jam pada jam itu.</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Aturan peringatan</div>', unsafe_allow_html=True)
    st.markdown(f"""
Status ditentukan dari **peluang hujan tertinggi dalam {konfig.JENDELA_PERINGATAN_JAM} jam ke depan**:

| Status | Syarat |
|---|---|
| ✅ Aman | peluang < {konfig.PELUANG_WASPADA * 100:.0f}% |
| ⚠️ Waspada | peluang ≥ {konfig.PELUANG_WASPADA * 100:.0f}% |
| 🚨 Siaga | peluang ≥ {konfig.PELUANG_SIAGA * 100:.0f}% |
""")
    st.warning("Angka ambang ini **nilai contoh** sampai mitra menentukan batas yang sesuai dengan kebutuhan "
               "mereka. Ubah di `konfig.py`.")

    st.markdown('<div class="section-title">Seberapa andal peringatan ini?</div>', unsafe_allow_html=True)
    keb = baca_hasil("final_peringatan_kebijakan.csv")
    if keb is None:
        st.info("Belum ada data keandalan. Jalankan `python evaluasi_peringatan.py` (atau `python latih_final.py`).")
    else:
        daftar = sorted(keb["Ambang_peluang"].unique())
        J = int(keb["Jendela_jam"].iloc[0])
        dasar = keb["Laju_hujan_dasar"].iloc[0]
        baris = []
        for nama, nilai in [("Waspada", konfig.PELUANG_WASPADA), ("Siaga", konfig.PELUANG_SIAGA)]:
            dekat = min(daftar, key=lambda a: abs(a - nilai))
            r = keb[keb["Ambang_peluang"] == dekat].iloc[0]
            baris.append({
                "Status": f"{nama} (peluang ≥ {dekat * 100:.0f}%)",
                "Menyala pada": f"{r.Persen_waktu_peringatan * 100:.1f}% waktu",
                f"Saat menyala, hujan ≥ {ambang:g} mm dalam {J} jam": "-" if pd.isna(r.Presisi) else f"{r.Presisi * 100:.0f}%",
                "Hujan yang didahului peringatan": "-" if pd.isna(r.Recall) else f"{r.Recall * 100:.0f}%"})
        st.dataframe(pd.DataFrame(baris), hide_index=True)
        st.caption(
            f"Pada data uji ({meta['periode_uji'][0][:10]} s.d. {meta['periode_uji'][1][:10]}), tanpa peringatan apa pun, "
            f"hujan ≥ {ambang:g} mm/jam terjadi dalam {J} jam berikutnya pada {dasar * 100:.1f}% jam. "
            "'Saat menyala' = dari semua saat peringatan aktif, berapa yang benar-benar diikuti hujan. "
            "'Hujan yang didahului peringatan' = dari semua saat yang diikuti hujan, berapa yang sempat diperingatkan. "
            "Peringatan tidak menangkap semua hujan: makin tinggi ambangnya, makin jarang menyala tapi makin sering benar.")

        with st.expander("Detail: peringatan per jam ke depan"):
            amb = baca_hasil("final_hujan_ambang.csv")
            if amb is not None:
                sub = amb[amb["Horizon"].isin([1, 3, 6, 12, 24])
                          & (amb["Ambang_peluang"] == min(sorted(amb["Ambang_peluang"].unique()),
                                                          key=lambda a: abs(a - konfig.PELUANG_WASPADA)))]
                tabel = pd.DataFrame({
                    "Jam ke depan": sub["Horizon"].values, "Jumlah peringatan": sub["N_peringatan"].values,
                    "Peringatan yang benar": [("-" if pd.isna(x) else f"{x * 100:.0f}%") for x in sub["Presisi"]],
                    "Hujan yang tertangkap": [("-" if pd.isna(x) else f"{x * 100:.0f}%") for x in sub["Recall"]]})
                st.dataframe(tabel, hide_index=True)
                st.caption("Kalau peringatan hanya dinilai pada satu jam tertentu (bukan aturan 6 jam di atas), "
                           "keandalannya turun cepat untuk jam-jam jauh.")

    # ── Notifikasi ──────────────────────────────────────────────────────────
    st.markdown('<div class="section-title">🔔 Notifikasi</div>', unsafe_allow_html=True)
    saluran = notifikasi.saluran_terkonfigurasi()
    for kolom, (nama_s, aktif) in zip(st.columns(2), saluran.items()):
        kolom.markdown(kartu(nama_s, "Aktif" if aktif else "Belum diatur", ""), unsafe_allow_html=True)

    with st.expander("👁️ Pratinjau pesan yang akan dikirim sekarang"):
        st.code(notifikasi.susun_pesan("pratinjau", status, pr, ambang, live["sekarang"]), language=None)
        st.caption("Ini hanya tampilan. Pesan sungguhan dikirim oleh `notifikasi.py` hanya saat status naik, "
                   f"atau sebagai pengingat tiap {konfig.COOLDOWN_PENGINGAT_MENIT} menit selama peringatan menyala.")

    if any(saluran.values()):
        if st.button("📨 Kirim pesan uji"):
            ok, teks = notifikasi.ringkas_hasil(notifikasi.kirim_semua(notifikasi.pesan_uji()))
            (st.success if ok else st.error)(teks)
    else:
        st.info("Notifikasi belum diaktifkan. Buka 'Cara mengaktifkan' di bawah.")

    with st.expander("⚙️ Cara mengaktifkan notifikasi"):
        st.markdown("""
1. Di Telegram, cari **@BotFather**, kirim `/newbot`, ikuti petunjuknya, lalu salin **token** yang diberikan.
2. Buka bot-mu dan tekan **Start** (bot tidak bisa mengirim pesan ke orang yang belum menyapanya).
3. Salin `.env.contoh` menjadi `.env`, lalu isi `TELEGRAM_BOT_TOKEN`.
4. Jalankan `python notifikasi.py --cari-chat-id`, lalu salin angkanya ke `TELEGRAM_CHAT_ID` di `.env`.
5. Jalankan `python notifikasi.py --uji` untuk mengirim pesan uji.
6. Agar mengecek otomatis: `python notifikasi.py --loop` (biarkan terminal terbuka), atau jadwalkan
   `python notifikasi.py --sekali` tiap jam. Detail ada di `PETUNJUK_NOTIFIKASI.md`.

**Jaga kerahasiaan token.** Jangan bagikan berkas `.env` dan jangan unggah ke GitHub.
""")
        st.caption("Dashboard hanya menampilkan. Pengecekan dan pengiriman dijalankan oleh `notifikasi.py`, "
                   "jadi komputer harus menyala dan skrip itu berjalan.")

    # ── Riwayat peringatan ──────────────────────────────────────────────────
    st.markdown('<div class="section-title">📜 Riwayat peringatan</div>', unsafe_allow_html=True)
    rw = notifikasi.baca_riwayat()
    if rw is None or rw.empty:
        st.info("Belum ada riwayat. Riwayat terisi setiap kali `python notifikasi.py` melakukan pengecekan.")
    else:
        rw = rw.copy()
        rw["Hujan terjadi?"] = notifikasi.tambah_verifikasi(rw, live["riwayat"], konfig.JENDELA_PERINGATAN_JAM, ambang)

        c1, c2, c3 = st.columns(3)
        c1.markdown(kartu("Pengecekan tercatat", f"{len(rw)}", ""), unsafe_allow_html=True)
        c2.markdown(kartu("Pesan terkirim", f"{int(rw['dikirim'].sum())}", ""), unsafe_allow_html=True)
        c3.markdown(kartu("Pengecekan terakhir", rw["waktu_cek"].iloc[-1].strftime("%d/%m %H:%M"), "WIB"),
                    unsafe_allow_html=True)

        warna_baris = [WARNA_LEVEL.get(l, "#9e9e9e") for l in rw["level"].tail(200)]
        data_grafik = rw.tail(200)
        fig_r = go.Figure(go.Bar(x=data_grafik["waktu_cek"], y=pd.to_numeric(data_grafik["peluang_maks"], errors="coerce") * 100,
                                 marker_color=warna_baris,
                                 hovertemplate="%{x}<br>peluang tertinggi %{y:.0f}%<extra></extra>"))
        for nilai, nama_l in [(konfig.PELUANG_WASPADA, "Waspada"), (konfig.PELUANG_SIAGA, "Siaga")]:
            fig_r.add_hline(y=nilai * 100, line_dash="dot", line_color=WARNA_LEVEL[nama_l])
        fig_r.update_layout(height=260, yaxis_title="Peluang tertinggi (%)", **PLOTLY_THEME)
        st.plotly_chart(fig_r, **LEBAR)
        st.caption("Tiap batang = satu pengecekan. Warna = status saat itu (abu-abu = data gagal diambil).")

        hanya = st.checkbox("Hanya yang dikirim sebagai pesan", value=True)
        tampil = rw[rw["dikirim"]] if hanya else rw
        tabel_r = pd.DataFrame({
            "Waktu cek": tampil["waktu_cek"].dt.strftime("%d/%m/%Y %H:%M"),
            "Status": tampil["level"],
            "Peluang tertinggi": pd.to_numeric(tampil["peluang_maks"], errors="coerce").map(
                lambda x: "-" if pd.isna(x) else f"{x * 100:.0f}%"),
            "Dikirim": tampil["dikirim"].map({True: "Ya", False: "Tidak"}),
            "Alasan": tampil["alasan"], "Hasil kirim": tampil["hasil_kirim"],
            f"Hujan ≥ {ambang:g} mm dalam {konfig.JENDELA_PERINGATAN_JAM} jam?": tampil["Hujan terjadi?"],
        }).iloc[::-1]
        st.dataframe(tabel_r, hide_index=True)

        kolom_ver = "Hujan terjadi?"
        dinilai = rw[rw["dikirim"] & rw["level"].isin(["Waspada", "Siaga"]) & (rw[kolom_ver] != "-")]
        if len(dinilai):
            st.caption(f"Dari {len(dinilai)} peringatan terkirim yang sudah bisa dinilai, "
                       f"{int((dinilai[kolom_ver] == 'Ya').sum())} diikuti hujan ≥ {ambang:g} mm/jam dalam "
                       f"{konfig.JENDELA_PERINGATAN_JAM} jam. Penilaian memakai data 3 hari terakhir, jadi jumlahnya "
                       "kecil dan hanya gambaran kasar. Peringatan 'Hujan terjadi? -' belum atau tidak bisa dinilai.")
        else:
            st.caption("Belum ada peringatan terkirim yang bisa dinilai (penilaian memakai data 3 hari terakhir).")


# ─────────────────────────────────────────────────────────────────────────────
# HALAMAN 3 — ANALISIS DATA (dipertahankan dari versi lama)
# ─────────────────────────────────────────────────────────────────────────────

elif page == "📈 Analisis Data":
    st.markdown("# 📈 Analisis Data Cuaca")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["📅 Pola Musiman", "🔗 Korelasi", "📊 Distribusi"])

    # ── Tab 1: Pola Musiman ─────────────────────────────────────────────────
    with tab1:
        st.markdown('<div class="section-title">Rata-rata Bulanan</div>', unsafe_allow_html=True)

        df_monthly = df.groupby("bulan").agg(
            suhu=("suhu", "mean"),
            kelembaban=("kelembaban", "mean"),
            curah_hujan=("curah_hujan", "sum"),
            kec_angin=("kec_angin", "mean"),
        ).reset_index()
        df_monthly["bulan_nama"] = df_monthly["bulan"].apply(lambda x: BULAN_ID[x-1])

        fig_monthly = make_subplots(
            rows=2, cols=2,
            subplot_titles=["Suhu Rata-rata (°C)", "Total Curah Hujan (mm)",
                            "Kelembaban (%)", "Kecepatan Angin (m/s)"],
            vertical_spacing=0.14, horizontal_spacing=0.08,
        )

        for (r, c, col, color) in [
            (1, 1, "suhu",        COLORS["suhu"]),
            (1, 2, "curah_hujan", COLORS["curah_hujan"]),
            (2, 1, "kelembaban",  COLORS["kelembaban"]),
            (2, 2, "kec_angin",   COLORS["kec_angin"]),
        ]:
            fig_monthly.add_trace(go.Bar(
                x=df_monthly["bulan_nama"],
                y=df_monthly[col],
                marker_color=color,
                opacity=0.85,
                showlegend=False,
            ), row=r, col=c)

        fig_monthly.update_layout(height=480, **PLOTLY_THEME)
        fig_monthly.update_annotations(font_color=COLORS["text"])
        st.plotly_chart(fig_monthly, **LEBAR)

        # Heatmap jam × bulan untuk suhu
        st.markdown('<div class="section-title">Heatmap Suhu: Jam vs Bulan</div>', unsafe_allow_html=True)
        pivot = df.pivot_table(values="suhu", index="jam", columns="bulan", aggfunc="mean")
        pivot.columns = [BULAN_ID[c-1] for c in pivot.columns]

        fig_heat = px.imshow(
            pivot,
            color_continuous_scale="RdYlBu_r",
            labels={"color": "°C"},
            aspect="auto",
        )
        fig_heat.update_layout(height=350, **PLOTLY_THEME)
        st.plotly_chart(fig_heat, **LEBAR)

    # ── Tab 2: Korelasi ─────────────────────────────────────────────────────
    with tab2:
        st.markdown('<div class="section-title">Matriks Korelasi</div>', unsafe_allow_html=True)

        num_cols = ["suhu", "kelembaban", "curah_hujan", "kec_angin"]
        corr = df[num_cols].corr().round(2)

        fig_corr = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu",
            zmin=-1, zmax=1,
            labels={"color": "Korelasi"},
        )
        fig_corr.update_layout(height=380, **PLOTLY_THEME)
        st.plotly_chart(fig_corr, **LEBAR)

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown('<div class="section-title">Suhu vs Kelembaban</div>', unsafe_allow_html=True)
            fig_scatter = px.scatter(
                df.sample(2000, random_state=42),
                x="suhu", y="kelembaban",
                color="label_cuaca",
                color_discrete_map=LABEL_COLORS,
                opacity=0.5, size_max=6,
            )
            fig_scatter.update_layout(height=300, **PLOTLY_THEME)
            st.plotly_chart(fig_scatter, **LEBAR)

        with col_r:
            st.markdown('<div class="section-title">Curah Hujan vs Kec. Angin</div>', unsafe_allow_html=True)
            fig_s2 = px.scatter(
                df[df["curah_hujan"] > 0].sample(min(2000, len(df[df["curah_hujan"] > 0])), random_state=1),
                x="curah_hujan", y="kec_angin",
                color="label_cuaca",
                color_discrete_map=LABEL_COLORS,
                opacity=0.5,
            )
            fig_s2.update_layout(height=300, **PLOTLY_THEME)
            st.plotly_chart(fig_s2, **LEBAR)

    # ── Tab 3: Distribusi ──────────────────────────────────────────────────
    with tab3:
        st.markdown('<div class="section-title">Distribusi Variabel Cuaca</div>', unsafe_allow_html=True)

        var_cols = {
            "suhu": (COLORS["suhu"], "Suhu (°C)"),
            "kelembaban": (COLORS["kelembaban"], "Kelembaban (%)"),
            "curah_hujan": (COLORS["curah_hujan"], "Curah Hujan (mm)"),
            "kec_angin": (COLORS["kec_angin"], "Kec. Angin (m/s)"),
        }
        col1, col2 = st.columns(2)
        for i, (var, (color, label)) in enumerate(var_cols.items()):
            data = df_filtered[var] if var != "curah_hujan" else df_filtered[df_filtered[var] > 0][var]
            fig_hist = px.histogram(
                data, nbins=40,
                color_discrete_sequence=[color],
                labels={"value": label, "count": "Frekuensi"},
                title=label,
            )
            fig_hist.update_layout(
                height=240, showlegend=False,
                title_font_color=COLORS["text"],
                **PLOTLY_THEME,
            )
            (col1 if i % 2 == 0 else col2).plotly_chart(fig_hist, **LEBAR)

# ─────────────────────────────────────────────────────────────────────────────
# HALAMAN 4 — EVALUASI MODEL
# ─────────────────────────────────────────────────────────────────────────────

elif page == "🤖 Evaluasi Model":
    st.markdown("# 🤖 Evaluasi Model")
    st.markdown("---")
    t1, t2, t3, t4, t5 = st.tabs(["⚖️ Perbandingan 3 Model", "⏱️ Akurasi per Jam ke Depan",
                                  "🌧️ Peluang Hujan", "🛰️ Validasi BMKG", "🧩 Fitur"])

    # ── Tab 1: Linear vs XGBoost vs LSTM ────────────────────────────────────
    with t1:
        ring = baca_hasil("v2_utama_ringkasan.csv")
        skor = baca_hasil("v2_utama_skor.csv")
        kej = baca_hasil("v2_utama_kejadian_hujan.csv")
        cfg = baca_json(os.path.join(konfig.FOLDER_HASIL, "v2_utama_config.json"))
        if ring is None:
            st.info("Belum ada hasil perbandingan. Jalankan `python bandingkan_model_v2.py` "
                    "(misalnya dengan `--seeds 3`), lalu muat ulang halaman ini.")
        else:
            if cfg:
                st.caption(f"{len(cfg['variabel'])} variabel · prediksi {cfg['horizon_jam']} jam ke depan · "
                           f"jendela {cfg['window_jam']} jam · {cfg['n_seed']} seed · "
                           f"{cfg['n_sampel_uji']:,} sampel uji · waktu: {cfg['waktu']}")
            metrik = st.radio("Metrik", ["MAE", "RMSE", "R2"], horizontal=True,
                              help="MAE/RMSE: makin kecil makin baik. R²: makin dekat 1 makin baik.")
            urut = [m for m in ["Naif (nilai terakhir)", "Linear Regression", "XGBoost", "LSTM"]
                    if m in ring["Model"].unique()]
            rata = ring.pivot(index="Model", columns="Target", values=f"{metrik}_rata").reindex(urut)
            sebar = ring.pivot(index="Model", columns="Target", values=f"{metrik}_sd").reindex(urut)
            st.dataframe(rata.round(3).astype(str) + " ± " + sebar.round(3).astype(str))
            st.caption("Rata-rata ± sebaran antar seed. Jika selisih dua model lebih kecil dari sebarannya, "
                       "anggap seri.")

            if skor is not None:
                skor = skor.rename(columns={skor.columns[0]: "Model"})
                st.markdown('<div class="section-title">Skor relatif terhadap tebakan naif</div>',
                            unsafe_allow_html=True)
                fig_s = px.bar(skor[~skor["Model"].str.startswith("Naif")], x="Model", y="Skor RMSE relatif",
                               color="Model", color_discrete_map=WARNA_MODEL, text_auto=".3f")
                fig_s.add_hline(y=1, line_dash="dot", line_color="#9e9e9e", annotation_text="= tebakan naif")
                fig_s.update_layout(height=320, showlegend=False, **PLOTLY_THEME)
                st.plotly_chart(fig_s, **LEBAR)
                st.caption("Rata-rata RMSE model dibagi RMSE tebakan naif, dirata-ratakan antar variabel. "
                           "Di bawah 1 = lebih baik dari naif; makin kecil makin baik.")
            if kej is not None:
                st.markdown('<div class="section-title">Deteksi kejadian hujan</div>', unsafe_allow_html=True)
                k2 = (kej.groupby(["Ambang_mm_jam", "Model"])[["Presisi", "Recall", "F1", "N_kejadian"]]
                      .mean().round(3).reset_index())
                st.dataframe(k2, hide_index=True)
                st.caption("Presisi = dari semua jam yang diprediksi hujan, berapa yang benar. "
                           "Recall = dari semua jam hujan nyata, berapa yang terdeteksi.")

    # ── Tab 2: akurasi vs jam ke depan ──────────────────────────────────────
    with t2:
        m = baca_hasil("final_metrik_horizon.csv")
        if m is None:
            st.info("Belum ada hasil. Jalankan `python latih_final.py`.")
        else:
            c1, c2 = st.columns(2)
            target = c1.selectbox("Variabel", sorted(m["Target"].unique()))
            ukuran = c2.radio("Ukuran galat", ["MAE", "RMSE"], horizontal=True)
            sub = m[m["Target"] == target]
            fig_h = px.line(sub, x="Horizon", y=ukuran, color="Model", color_discrete_map=WARNA_MODEL, markers=True)
            fig_h.update_layout(height=360, xaxis_title="Jam ke depan", yaxis_title=ukuran, **PLOTLY_THEME)
            st.plotly_chart(fig_h, **LEBAR)

            pv = sub.pivot(index="Horizon", columns="Model", values=ukuran)
            naif_terbaik = pv[[c for c in pv.columns if c.startswith("Naif")]].min(axis=1)
            pilih = [h for h in (1, 3, 6, 12, 18, 24) if h in pv.index]
            tabel = pd.DataFrame({
                "Jam ke depan": pilih,
                f"XGBoost ({ukuran})": pv.loc[pilih, "XGBoost"].round(3).values,
                f"Naif terbaik ({ukuran})": naif_terbaik.loc[pilih].round(3).values,
                "Lebih kecil dari naif terbaik": ((1 - pv.loc[pilih, "XGBoost"] / naif_terbaik.loc[pilih]) * 100)
                .round(0).astype(int).astype(str).values + "%",
            })
            st.dataframe(tabel, hide_index=True)
            st.caption("Dua pembanding naif: 'nilai terakhir' (jam ini dianggap sama dengan jam target) dan "
                       "'jam sama kemarin'. Yang dipakai di tabel adalah yang galatnya lebih kecil, supaya "
                       "perbandingannya ketat. Makin jauh jamnya, makin tipis keunggulan model.")

    # ── Tab 3: peluang hujan ────────────────────────────────────────────────
    with t3:
        hh = baca_hasil("final_hujan_horizon.csv")
        kal = baca_hasil("final_kalibrasi.csv")
        if hh is None:
            st.info("Belum ada hasil. Jalankan `python latih_final.py`.")
        else:
            st.caption(f"Peluang hujan ≥ {konfig.AMBANG_HUJAN_MM:g} mm/jam. Pada data uji, "
                       f"{hh['N_hujan_uji'].iloc[0]} dari {hh['N_uji'].iloc[0]:,} jam adalah hujan nyata "
                       f"({hh['N_hujan_uji'].iloc[0] / hh['N_uji'].iloc[0] * 100:.1f}%).")
            laju_uji = hh["N_hujan_uji"].iloc[0] / hh["N_uji"].iloc[0]
            laju_latih = hh["Laju_dasar_latih"].iloc[0]
            if laju_latih > 0 and abs(laju_uji - laju_latih) / laju_latih > 0.3:
                st.warning(f"Laju hujan data uji ({laju_uji * 100:.1f}%) berbeda jauh dari data latih "
                           f"({laju_latih * 100:.1f}%): periode uji lebih {'kering' if laju_uji < laju_latih else 'basah'}. "
                           "Angka evaluasi bisa berbeda di musim lain.")
            fig_a = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                                  subplot_titles=["AUC (0,5 = acak, 1 = sempurna)",
                                                  "Brier Skill Score (0 = sama dengan rata-rata musim)"])
            fig_a.add_trace(go.Scatter(x=hh["Horizon"], y=hh["AUC"], mode="lines+markers",
                                       line=dict(color="#38b2d8")), row=1, col=1)
            fig_a.add_trace(go.Scatter(x=hh["Horizon"], y=hh["BSS"], mode="lines+markers",
                                       line=dict(color="#ffa726")), row=1, col=2)
            fig_a.add_hline(y=0.5, line_dash="dot", line_color="#9e9e9e", row=1, col=1)
            fig_a.add_hline(y=0, line_dash="dot", line_color="#9e9e9e", row=1, col=2)
            fig_a.update_xaxes(title_text="Jam ke depan")
            fig_a.update_layout(height=320, showlegend=False, **PLOTLY_THEME)
            fig_a.update_annotations(font_color=COLORS["text"])
            st.plotly_chart(fig_a, **LEBAR)
            st.caption("Makin jauh jamnya, kemampuan model membedakan jam hujan dan tidak hujan menurun. "
                       "Saat Brier Skill Score mendekati 0, peluang yang diberikan hampir sama dengan "
                       "peluang rata-rata musim.")

            if kal is not None:
                st.markdown('<div class="section-title">Kalibrasi: apakah "40%" benar-benar berarti 40%?</div>',
                            unsafe_allow_html=True)
                hz = st.selectbox("Jam ke depan", sorted(kal["Horizon"].unique()),
                                  index=min(2, kal["Horizon"].nunique() - 1))
                kk = kal[kal["Horizon"] == hz]
                fig_k = go.Figure()
                fig_k.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Kalibrasi sempurna",
                                           line=dict(color="#9e9e9e", dash="dot")))
                fig_k.add_trace(go.Scatter(x=kk["Rata_prediksi"], y=kk["Frekuensi_nyata"], mode="lines+markers",
                                           name="Model", marker=dict(size=np.clip(kk["N"] / kk["N"].max() * 28, 7, 28),
                                                                     color="#38b2d8"),
                                           text=kk["N"], hovertemplate="prediksi %{x:.2f}<br>nyata %{y:.2f}"
                                                                       "<br>n=%{text}<extra></extra>"))
                fig_k.update_layout(height=340, xaxis_title="Peluang yang diprediksi", yaxis_title="Frekuensi hujan nyata",
                                    **PLOTLY_THEME)
                st.plotly_chart(fig_k, **LEBAR)
                st.caption("Titik di dekat garis putus-putus = peluangnya jujur. Ukuran titik = jumlah jam di kelompok itu.")

        keb3 = baca_hasil("final_peringatan_kebijakan.csv")
        if keb3 is not None:
            J3 = int(keb3["Jendela_jam"].iloc[0])
            st.markdown(f'<div class="section-title">Aturan peringatan ({J3} jam ke depan): presisi dan recall</div>',
                        unsafe_allow_html=True)
            fig_kb = go.Figure()
            fig_kb.add_trace(go.Scatter(x=keb3["Ambang_peluang"] * 100, y=keb3["Presisi"] * 100, mode="lines+markers",
                                        name="Presisi (peringatan yang benar)", line=dict(color="#38b2d8")))
            fig_kb.add_trace(go.Scatter(x=keb3["Ambang_peluang"] * 100, y=keb3["Recall"] * 100, mode="lines+markers",
                                        name="Recall (hujan yang tertangkap)", line=dict(color="#ffa726")))
            fig_kb.add_hline(y=keb3["Laju_hujan_dasar"].iloc[0] * 100, line_dash="dot", line_color="#9e9e9e",
                             annotation_text="peluang hujan tanpa peringatan")
            fig_kb.update_layout(height=320, xaxis_title="Ambang peluang untuk menyalakan peringatan (%)",
                                 yaxis_title="%", legend=dict(orientation="h", y=1.15), **PLOTLY_THEME)
            st.plotly_chart(fig_kb, **LEBAR)
            st.caption("Makin tinggi ambang, peringatan makin jarang menyala tapi makin sering benar, dan makin banyak "
                       "hujan yang terlewat.")

    # ── Tab 4: validasi BMKG ────────────────────────────────────────────────
    with t4:
        vb = baca_hasil("validasi_bmkg.csv")
        vbul = baca_hasil("validasi_bmkg_bulanan.csv")
        if vb is None:
            st.info("Belum ada hasil validasi. Jalankan `python validasi_bmkg.py`.")
        else:
            st.markdown("Data Open-Meteo (dipakai melatih model) dibandingkan dengan pengamatan bulanan "
                        "dua stasiun BMKG di Semarang. Bias = Open-Meteo dikurangi BMKG.")
            st.dataframe(vb, hide_index=True)
            if vbul is not None:
                pasangan = {"Suhu (°C)": ("om_temp", "temp_avg"), "Kelembapan (%)": ("om_hum", "hum_avg"),
                            "Kecepatan angin (m/s)": ("om_wind", "wind_avg"),
                            "Curah hujan (mm/bulan)": ("om_rain", "rainfall")}
                pilih = st.selectbox("Variabel", list(pasangan))
                kol_om, kol_bm = pasangan[pilih]
                fig_v = go.Figure()
                for i, (stasiun, g) in enumerate(vbul.groupby("Stasiun")):
                    if i == 0:
                        fig_v.add_trace(go.Scatter(x=g["Periode"], y=g[kol_om], name="Open-Meteo", mode="lines+markers",
                                                   line=dict(color="#e0e0e0", dash="dash")))
                    fig_v.add_trace(go.Scatter(x=g["Periode"], y=g[kol_bm], name=f"BMKG {stasiun[:5]}",
                                               mode="lines+markers"))
                fig_v.update_layout(height=340, yaxis_title=pilih, legend=dict(orientation="h", y=1.15),
                                    **PLOTLY_THEME)
                st.plotly_chart(fig_v, **LEBAR)
            st.caption("Validasi hanya pada rata-rata/total bulanan (data BMKG dari portal hanya bulanan) dan "
                       "tidak membuktikan ketepatan per jam.")

    # ── Tab 5: fitur ────────────────────────────────────────────────────────
    with t5:
        meta5 = baca_json(os.path.join(konfig.FOLDER_MODEL, "meta.json"))
        imp = baca_hasil("final_importance.csv")
        if meta5:
            nv = len(meta5["variabel"])
            st.markdown(f"**{meta5['n_fitur']} fitur** = {nv} variabel × 24 jam terakhir ({nv * 24}) + 4 fitur waktu "
                        f"(jam & bulan dalam bentuk sin/cos).")
            st.markdown("Variabel: " + ", ".join(f"`{v}`" for v in meta5["variabel"]) + ". "
                        "Yang diprediksi: " + ", ".join(f"`{v}`" for v in meta5["target"]) + ".")
        if imp is None:
            st.info("Belum ada hasil. Jalankan `python latih_final.py`.")
        else:
            c1, c2 = st.columns(2)
            daftar_model = sorted(imp["Model"].unique())
            idx = daftar_model.index("Klasifikasi: peluang hujan") if "Klasifikasi: peluang hujan" in daftar_model else 0
            mdl = c1.selectbox("Model", daftar_model, index=idx)
            hz5 = c2.selectbox("Jam ke depan", sorted(imp["Horizon"].unique()), index=1)
            sub = imp[(imp["Model"] == mdl) & (imp["Horizon"] == hz5)].sort_values("Penting")
            fig_i = px.bar(sub, x=sub["Penting"] * 100, y="Variabel", orientation="h",
                           color_discrete_sequence=["#38b2d8"], labels={"x": "Kontribusi (%)"})
            fig_i.update_layout(height=300, xaxis_title="Kontribusi (%)", **PLOTLY_THEME)
            st.plotly_chart(fig_i, **LEBAR)
            st.caption("Kontribusi = jumlah pentingnya (gain) seluruh lag 24 jam dari satu variabel, dinormalkan "
                       "menjadi 100%. Ini menunjukkan variabel mana yang paling dipakai model, bukan bukti "
                       "sebab-akibat.")

# ─────────────────────────────────────────────────────────────────────────────
# HALAMAN 5 — METODOLOGI & BATASAN
# ─────────────────────────────────────────────────────────────────────────────

elif page == "ℹ️ Metodologi & Batasan":
    st.markdown("# ℹ️ Metodologi & Batasan")
    st.markdown("---")
    meta6 = baca_json(os.path.join(konfig.FOLDER_MODEL, "meta.json"))
    vb6 = baca_hasil("validasi_bmkg.csv")

    st.markdown("### Tujuan")
    st.markdown("Memberi prakiraan cuaca Semarang 24 jam ke depan, termasuk **peluang hujan tiap jam** dan "
                "**peringatan dini hujan**, dari pola data historis dengan Machine Learning.")

    st.markdown("### Sumber data")
    st.markdown("""
- **Data latih:** Open-Meteo Historical Weather API, per jam, titik koordinat Semarang. Menurut dokumentasi
  Open-Meteo, data historis ini berbasis *reanalysis* (mis. ERA5 dari ECMWF), yaitu hasil model atmosfer yang
  menyerap berbagai pengamatan. **Bukan pengukuran langsung stasiun.** Resolusi bergantung produk yang dipilih.
- **Data saat dashboard berjalan:** 24 jam terakhir dari Open-Meteo Forecast API. Hanya jam yang sudah lewat
  yang dipakai model. Prakiraan Open-Meteo untuk jam ke depan hanya muncul sebagai pembanding.
- **Validasi:** pengamatan bulanan dua stasiun BMKG (96835 Klimatologi Jawa Tengah dan 96837 Maritim Tanjung Emas),
  November 2024 sampai Oktober 2026.
""")
    if vb6 is not None:
        hujan = vb6[vb6["Variabel"].str.contains("hujan", case=False)]
        if len(hujan):
            persen = (hujan["Bias (OM - BMKG)"] / hujan["Rata-rata BMKG"] * 100).round(0)
            st.markdown(f"Hasil validasi: total curah hujan bulanan Open-Meteo **{abs(persen.max()):.0f}–"
                        f"{abs(persen.min()):.0f}% {'lebih rendah' if persen.max() < 0 else 'berbeda'}** dari BMKG "
                        "(rentang dua stasiun). Detail di halaman Evaluasi Model, tab Validasi BMKG.")

    st.markdown("### Fitur dan model")
    if meta6:
        st.markdown(f"- {meta6['n_fitur']} fitur: {len(meta6['variabel'])} variabel × 24 jam terakhir + "
                    "jam & bulan (sin/cos).")
    st.markdown("""
- **Prakiraan:** satu model XGBoost untuk tiap variabel (suhu, kelembapan, curah hujan, kecepatan angin) dan tiap
  jam ke depan (1 sampai 24), jadi 96 model regresi.
- **Peluang hujan:** satu model klasifikasi XGBoost per jam ke depan untuk kejadian curah hujan ≥ 1 mm/jam,
  probabilitasnya dikalibrasi (isotonic) memakai data validasi.
- **Pembanding:** Linear Regression dan LSTM (halaman Evaluasi Model), serta dua tebakan naif.
""")
    if meta6:
        st.markdown(f"- **Pembagian data:** berurutan menurut waktu (latih 70%, validasi 15%, uji 15%). "
                    f"Periode uji: {meta6['periode_uji'][0][:10]} s.d. {meta6['periode_uji'][1][:10]}.")
        if meta6.get("mode_cepat"):
            st.warning("Model ini dilatih dengan **mode cepat** (uji coba). Jalankan `python latih_final.py` "
                       "tanpa `--cepat` untuk hasil final.")

    st.markdown("### Batasan")
    st.markdown("""
1. **Data latih adalah reanalysis, bukan pengukuran.** Curah hujan khususnya cenderung lebih rendah dari BMKG.
2. **Akurasi menurun seiring jam ke depan.** Pada jam-jam jauh, keunggulan model atas tebakan sederhana tipis dan
   peluang hujan mendekati peluang rata-rata musim.
3. **Hujan ≥ 1 mm/jam jarang dan tiba-tiba.** Peringatan dari model ini menangkap hanya sebagian kejadian
   (lihat halaman Peringatan Dini untuk presisi dan recall).
4. **Periode uji tidak mencakup seluruh musim**, jadi performa di puncak musim hujan belum teruji penuh.
5. **Pergeseran sumber data:** model dilatih dengan data arsip, sedangkan saat berjalan memakai data Forecast API.
   Perbedaan kecil di antara keduanya mungkin ada.
6. **Satu titik lokasi** untuk seluruh Semarang.
7. **Ambang peringatan adalah nilai contoh**, belum ditentukan bersama mitra. Ini **bukan** pengganti peringatan
   resmi BMKG.
""")
    st.markdown("### Rencana pengembangan")
    st.markdown("- Notifikasi berjalan 24 jam di server (sekarang masih di komputer lokal).\n"
                "- Data BMKG harian atau per jam (permintaan resmi) untuk validasi dan koreksi bias hujan.\n"
                "- Penentuan ambang peringatan bersama mitra.\n"
                "- Pemasangan online agar bisa dibuka dosen dan mitra.")
