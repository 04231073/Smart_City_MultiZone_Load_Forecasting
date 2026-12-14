import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import io
import zipfile
import urllib.request
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==============================================================================
# KONFIGURASI HALAMAN & IDENTITAS VISUAL (LIGHT MODE PROFESIONAL)
# ==============================================================================
st.set_page_config(
    page_title="Dashboard Riset Forecasting Daya Multi-Zona | GA-PSO-RNN",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }

    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }

    /* Header Utama dengan Latar Terang & Aksen Biru-Teal Akademik */
    .academic-header {
        background: linear-gradient(135deg, #EFF6FF 0%, #F0FDFA 100%);
        border: 1px solid #BAE6FD;
        border-left: 6px solid #0284C7;
        padding: 1.5rem 1.8rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
    }
    .academic-header h1 {
        color: #0F172A;
        font-size: 1.55rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        line-height: 1.3;
    }
    .academic-header p {
        color: #334155;
        font-size: 0.92rem;
        margin: 0;
        line-height: 1.5;
    }

    /* Kartu Metrik KPI */
    div[data-testid="metric-container"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1rem 1.1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }

    /* Kotak Informasi Metodologi */
    .info-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
    }
    .info-card h4 {
        color: #0284C7;
        font-size: 1.02rem;
        margin-top: 0;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# INISIALISASI SESSION STATE UNTUK PENYIMPANAN FILE UPLOAD PERSISTEN
# ==============================================================================
if "uploaded_files_store" not in st.session_state:
    st.session_state["uploaded_files_store"] = {}

# URL Raw GitHub untuk pemuatan otomatis artefak hasil eksperimen
GITHUB_RAW_BASE = "https://raw.githubusercontent.com/wahyudiyanto/GA-PSO-RNN/main/"

@st.cache_data(show_spinner=False, ttl=3600)
def fetch_github_bytes(filename):
    """Mengunduh file dari repositori GitHub secara aman jika tidak ada di lokal."""
    url = GITHUB_RAW_BASE + filename.replace(" ", "%20")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            if resp.status == 200:
                return resp.read()
    except Exception:
        return None
    return None

def get_file_bytes(filename):
    """Prioritas sumber file: 1. Session State Upload -> 2. File Lokal -> 3. GitHub Raw."""
    if filename in st.session_state["uploaded_files_store"]:
        return st.session_state["uploaded_files_store"][filename]
    if os.path.exists(filename):
        with open(filename, "rb") as f:
            return f.read()
    return fetch_github_bytes(filename)

@st.cache_data(show_spinner=False)
def parse_csv_bytes(raw_bytes):
    return pd.read_csv(io.BytesIO(raw_bytes))

def read_csv_safe(filename):
    raw = get_file_bytes(filename)
    if raw is not None:
        try:
            return parse_csv_bytes(raw)
        except Exception:
            return None
    return None

def persistent_uploader(label, target_key, widget_key):
    """Widget uploader yang menyimpan hasil unggahan ke session_state agar tidak hilang saat pindah tab."""
    up = st.file_uploader(label, type=["csv"], key=widget_key)
    if up is not None:
        st.session_state["uploaded_files_store"][target_key] = up.getvalue()
    if target_key in st.session_state["uploaded_files_store"]:
        return parse_csv_bytes(st.session_state["uploaded_files_store"][target_key])
    return None

def normalisasi_df_forecast(df):
    """Menjamin kolom Step, Seed, dan penamaan kolom daya konsisten untuk semua model."""
    if df is None:
        return None
    df = df.copy()
    if "Seed" not in df.columns:
        df["Seed"] = 42
    if "Step" not in df.columns:
        df["Step"] = df.groupby("Seed").cumcount()
    return df

@st.cache_data(show_spinner=False)
def load_artifacts():
    """Memuat seluruh artefak JSON dan CSV riset secara efisien."""
    artifacts = {}

    # 1. Konfigurasi JSON
    konfig_bytes = get_file_bytes("konfigurasi_W14.json")
    if konfig_bytes:
        try:
            artifacts["konfig"] = json.loads(konfig_bytes.decode("utf-8"))
        except Exception:
            pass

    # 2. CSV Utama (Model A, B, C, D, GA, PSO)
    for key, fname in [
        ("pso_conv", "pso_d_convergence.csv"),
        ("eval_d", "eval_model_D.csv"),
        ("zona_d", "eval_model_D_per_zona.csv"),
        ("fc_b_elim", "forecast_model_B_dengan_eliminasi_all_seeds.csv"),
        ("fc_b_no_elim", "forecast_model_B_tanpa_eliminasi_all_seeds.csv"),
        ("fc_c_all", "forecast_model_C_all_seeds.csv"),
        ("eval_c_all", "eval_model_C_all_seeds.csv"),
        ("fc_d_elim", "forecast_model_D_dengan_eliminasi_all_seeds.csv"),
        ("fc_d_no_elim", "forecast_model_D_tanpa_eliminasi_all_seeds.csv"),
    ]:
        data = read_csv_safe(fname)
        if data is not None:
            artifacts[key] = data

    # Gabungkan metrik evaluasi Model D (Dengan vs Tanpa Eliminasi)
    df_eval_d_elim = read_csv_safe("eval_model_D_dengan_eliminasi_all_seeds.csv")
    df_eval_d_no_elim = read_csv_safe("eval_model_D_tanpa_eliminasi_all_seeds.csv")
    eval_d_list = [d for d in [df_eval_d_elim, df_eval_d_no_elim] if d is not None]
    if eval_d_list:
        artifacts["eval_d_all"] = pd.concat(eval_d_list, ignore_index=True)

    # 3. ZIP Ekstraksi untuk Model A & GA Detail
    zip_bytes = get_file_bytes("W14_Hasil_Model_A_dan_GA.zip")
    if zip_bytes:
        try:
            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                for member in zf.namelist():
                    base_name = os.path.basename(member)
                    if base_name == "forecast_model_A_all_seeds.csv":
                        artifacts["fc_a_all"] = pd.read_csv(zf.open(member))
                    elif base_name == "eval_model_A_all_seeds.csv":
                        artifacts["eval_a_all"] = pd.read_csv(zf.open(member))
                    elif base_name == "ga_konvergensi_all_seeds.csv":
                        artifacts["ga_conv_all"] = pd.read_csv(zf.open(member))
                    elif base_name == "ga_log_generasi_all_seeds.csv":
                        artifacts["ga_log_all"] = pd.read_csv(zf.open(member))
                    elif base_name == "ga_populasi_awal_all_seeds.csv":
                        artifacts["ga_pop_init"] = pd.read_csv(zf.open(member))
                    elif base_name == "ga_populasi_akhir_all_seeds.csv":
                        artifacts["ga_pop_final"] = pd.read_csv(zf.open(member))
                    elif base_name == "eval_model_B_dengan_eliminasi_all_seeds.csv":
                        artifacts["eval_b_elim"] = pd.read_csv(zf.open(member))
                    elif base_name == "eval_model_B_tanpa_eliminasi_all_seeds.csv":
                        artifacts["eval_b_no_elim"] = pd.read_csv(zf.open(member))
        except Exception:
            pass

    # Fallback jika CSV diekstrak terpisah di direktori/GitHub
    for key, fname in [
        ("fc_a_all", "forecast_model_A_all_seeds.csv"),
        ("eval_a_all", "eval_model_A_all_seeds.csv"),
        ("ga_conv_all", "ga_konvergensi_all_seeds.csv"),
        ("ga_log_all", "ga_log_generasi_all_seeds.csv"),
        ("ga_pop_init", "ga_populasi_awal_all_seeds.csv"),
        ("ga_pop_final", "ga_populasi_akhir_all_seeds.csv"),
        ("eval_b_elim", "eval_model_B_dengan_eliminasi_all_seeds.csv"),
        ("eval_b_no_elim", "eval_model_B_tanpa_eliminasi_all_seeds.csv"),
    ]:
        if key not in artifacts:
            data = read_csv_safe(fname)
            if data is not None:
                artifacts[key] = data

    return artifacts

def slice_window_ringan(df_seed, start_idx, window_size):
    """Memotong rentang observasi uji agar grafik sangat responsif tanpa lag."""
    end_idx = min(start_idx + window_size, len(df_seed))
    return df_seed.iloc[start_idx:end_idx]

def render_window_controls(total_len, prefix_key):
    """Menampilkan kontrol jendela waktu uji yang interaktif dan ringan."""
    c1, c2 = st.columns([2, 1])
    with c2:
        win_size = st.selectbox(
            "Rentang Tampilan Grafik:",
            options=[144, 432, 1008, 2016, total_len],
            index=2 if total_len >= 1008 else 0,
            format_func=lambda x: (
                f"1 Hari (144 titik)" if x == 144 else
                f"3 Hari (432 titik)" if x == 432 else
                f"1 Minggu (1.008 titik)" if x == 1008 else
                f"2 Minggu (2.016 titik)" if x == 2016 else
                f"Seluruh Data Uji ({total_len:,} titik)"
            ),
            key=f"{prefix_key}_win"
        )
    max_start = max(0, total_len - win_size)
    with c1:
        if max_start > 0:
            start_idx = st.slider(
                "Geser Posisi Awal Waktu Uji (Indeks 10 Menitan):",
                min_value=0, max_value=max_start, value=0, step=144,
                key=f"{prefix_key}_start"
            )
        else:
            start_idx = 0
            st.info(f"Menampilkan keseluruhan {total_len:,} langkah waktu evaluasi.")
    return start_idx, win_size

# ==============================================================================
# LOAD DATA ARTEFAK
# ==============================================================================
art = load_artifacts()

# ==============================================================================
# HEADER UTAMA
# ==============================================================================
st.markdown("""
<div class="academic-header">
    <h1>Optimasi Hibrida Genetic Algorithm dan Particle Swarm Optimization pada Recurrent Neural Network untuk Forecasting Konsumsi Daya Listrik Multi-Zona</h1>
    <p>Evaluasi Empiris Lintas Model (Model A, B, C, dan D) pada Dataset Tetuan City (Interval 10 Menit — Zone 1 Quads, Zone 2 Smir, Zone 3 Boussafou)</p>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# NAVIGASI SIDEBAR
# ==============================================================================
with st.sidebar:
    st.markdown("### Navigasi Eksperimen")
    menu_aktif = st.radio(
        "Pilih Tahapan Pengujian:",
        [
            "00  Ringkasan & Metodologi Riset",
            "01  Model A (Baseline RNN)",
            "02  Model B (GA + RNN)",
            "03  Model C (PSO + RNN)",
            "04  Model D (GA + PSO + RNN)"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("**Spesifikasi Dataset & Pembagian**")
    st.caption(
        "• Sumber: Tetuan City Power Consumption\n"
        "• Total Sampel Bersih: 52.272 baris\n"
        "• Train (70%): 36.590 baris\n"
        "• Validation (15%): 7.840 baris\n"
        "• Test (15%): 7.842 baris\n"
        "• Fitur Kandidat: 18 variabel"
    )

    st.markdown("---")
    st.markdown("**Status File Tersimpan di Sesi**")
    uploaded_keys = list(st.session_state["uploaded_files_store"].keys())
    if uploaded_keys:
        for k in uploaded_keys:
            st.success(f"Tersimpan: {k}", icon="✅")
    else:
        st.caption("Menggunakan file otomatis dari GitHub / lokal.")

# ==============================================================================
# HALAMAN 00: RINGKASAN & METODOLOGI RISET
# ==============================================================================
if menu_aktif == "00  Ringkasan & Metodologi Riset":
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Model A (Baseline RNN)", "1.000,29 kW", "R² = 0,9477 | 18 Fitur", delta_color="off")
    m2.metric("Model B (GA + RNN)", "1.976,66 kW", "R² = 0,8295 | 10 Fitur", delta_color="inverse")
    m3.metric("Model C / D Tanpa Eliminasi", "879,75 kW", "R² = 0,9636 | -12,05% RMSE")
    m4.metric("Model D Dengan Eliminasi", "1.838,35 kW", "R² = 0,8456 | -7,00% vs Model B")

    st.markdown("#### Rekapitulasi Performa Empiris Lintas Model (Test Set — 7.842 Observasi)")
    df_rekap = pd.DataFrame([
        {
            "Konfigurasi Model": "Model A (Baseline RNN)",
            "Seleksi Fitur (GA)": "Tidak (18 Fitur Penuh)",
            "Tuning Hyperparameter (PSO)": "Tidak (Manual: 64 / 144 / 0.001)",
            "Test MAE (kW)": 755.74,
            "Test RMSE (kW)": 1000.29,
            "Test R²": 0.9477,
            "Keterangan": "Acuan dasar performa tanpa optimasi metaheuristik"
        },
        {
            "Konfigurasi Model": "Model B (GA + RNN)",
            "Seleksi Fitur (GA)": "Ya (10 Fitur Terpilih)",
            "Tuning Hyperparameter (PSO)": "Tidak (Manual: 64 / 144 / 0.001)",
            "Test MAE (kW)": 1692.47,
            "Test RMSE (kW)": 1976.66,
            "Test R²": 0.8295,
            "Keterangan": "Eliminasi Z1_Lag_1 menaikkan error signifikan"
        },
        {
            "Konfigurasi Model": "Model C / D Tanpa Eliminasi (PSO + RNN)",
            "Seleksi Fitur (GA)": "Tidak (18 Fitur Penuh)",
            "Tuning Hyperparameter (PSO)": "Ya (96 unit / 144 step / LR 0.002065)",
            "Test MAE (kW)": 685.02,
            "Test RMSE (kW)": 879.75,
            "Test R²": 0.9636,
            "Keterangan": "Performa terbaik; menekan RMSE sebesar 12,05%"
        },
        {
            "Konfigurasi Model": "Model D Dengan Eliminasi (GA + PSO + RNN)",
            "Seleksi Fitur (GA)": "Ya (10 Fitur Terpilih)",
            "Tuning Hyperparameter (PSO)": "Ya (64 unit / 144 step / LR 0.001361)",
            "Test MAE (kW)": 1562.21,
            "Test RMSE (kW)": 1838.35,
            "Test R²": 0.8456,
            "Keterangan": "PSO memperbaiki Model B (-7,00%), namun tertahan hilangnya fitur lag"
        }
    ])
    st.dataframe(df_rekap, use_container_width=True, hide_index=True)

    col_left, col_right = st.columns([1.2, 1])
    with col_left:
        fig_bar = px.bar(
            df_rekap, x="Konfigurasi Model", y="Test RMSE (kW)",
            text_auto=".2f", color="Konfigurasi Model",
            color_discrete_sequence=["#64748B", "#94A3B8", "#0D9488", "#0284C7"],
            title="Perbandingan Error Prediksi Test RMSE Antar Model (kW)"
        )
        fig_bar.update_layout(
            plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
            showlegend=False, xaxis_title="", yaxis_title="Test RMSE (kW)",
            height=380, margin=dict(l=20, r=20, t=50, b=20)
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        st.markdown("""
        <div class="info-card">
            <h4>Temuan Ilmiah Utama Penelitian</h4>
            <p style="font-size:0.9rem; color:#334155; line-height:1.6;">
                1. <b>Dominasi Fitur Autoregresif Jangka Pendek:</b> Pada deret waktu beban listrik interval 10 menit, fitur <code>Z1_Lag_1</code> dan <code>Z3_Lag_1</code> menyimpan informasi inersia beban sesaat yang sangat krusial.<br><br>
                2. <b>Dampak Eliminasi Fitur oleh GA:</b> Ketika Genetic Algorithm mengeliminasi 8 dari 18 fitur (termasuk <code>Z1_Lag_1</code>), informasi autokorelasi jangka pendek terputus sehingga RMSE melonjak dari 1.000,29 kW menjadi 1.976,66 kW.<br><br>
                3. <b>Efektivitas Tuning PSO:</b> Particle Swarm Optimization secara konsisten berhasil menurunkan error baik pada subset fitur tereduksi (Model D vs B: turun 7,00%) maupun pada set fitur penuh (Model C vs A: turun 12,05% menjadi 879,75 kW).
            </p>
        </div>
        """, unsafe_allow_html=True)

    if "konfig" in art:
        konfig = art["konfig"]
        st.markdown("#### Struktur 18 Fitur Kandidat dalam Eksperimen")
        fitur_all = konfig.get("fitur_kandidat", [])
        fitur_ga = set(konfig.get("fitur_ga", []))
        df_fitur = pd.DataFrame([
            {
                "No": i + 1,
                "Nama Variabel": f,
                "Kategori": (
                    "Meteorologi" if f in ["Temperature", "Humidity", "Wind Speed", "general diffuse flows", "diffuse flows"]
                    else "Siklus Waktu (Cyclical)" if ("sin" in f or "cos" in f)
                    else "Autoregresif Historis (Lag)"
                ),
                "Status pada Model B & D (GA)": "Terpilih (10 Fitur)" if f in fitur_ga else "Dieliminasi (8 Fitur)"
            }
            for i, f in enumerate(fitur_all)
        ])
        st.dataframe(df_fitur, use_container_width=True, hide_index=True)

# ==============================================================================
# HALAMAN 01: MODEL A (BASELINE RNN)
# ==============================================================================
elif menu_aktif == "01  Model A (Baseline RNN)":
    tab1, tab2 = st.tabs(["Grafik Hasil Forecasting Multi-Seed", "Evaluasi & Konfigurasi Baseline"])

    df_fc_a = normalisasi_df_forecast(art.get("fc_a_all"))
    df_ev_a = art.get("eval_a_all")

    if df_fc_a is None or df_ev_a is None:
        with st.expander("Unggah File CSV Model A (Otomatis Tersimpan Selama Sesi Aktif)", expanded=True):
            if df_fc_a is None:
                df_fc_a = normalisasi_df_forecast(persistent_uploader(
                    "Unggah forecast_model_A_all_seeds.csv", "forecast_model_A_all_seeds.csv", "up_a_fc"
                ))
            if df_ev_a is None:
                df_ev_a = persistent_uploader(
                    "Unggah eval_model_A_all_seeds.csv", "eval_model_A_all_seeds.csv", "up_a_ev"
                )

    with tab1:
        st.markdown("#### Kurva Prediksi vs Beban Aktual — Model A (Baseline RNN 18 Fitur)")
        if df_fc_a is not None:
            c1, c2 = st.columns([1, 1])
            seeds_a = sorted(df_fc_a["Seed"].unique().tolist())
            pilih_seed_a = c1.selectbox("Pilih Seed Eksperimen:", seeds_a, key="a_seed_sel")
            pilih_zona_a = c2.selectbox("Pilih Zona Distribusi:", ["Zone 1", "Zone 2", "Zone 3"], key="a_zona_sel")
            z_num = pilih_zona_a.split(" ")[1]

            df_a_seed = df_fc_a[df_fc_a["Seed"] == pilih_seed_a].reset_index(drop=True)
            start_idx, win_size = render_window_controls(len(df_a_seed), "mod_a")
            sub_a = slice_window_ringan(df_a_seed, start_idx, win_size)

            fig_a = go.Figure()
            fig_a.add_trace(go.Scattergl(
                x=sub_a["Step"], y=sub_a[f"Actual_Z{z_num}_kW"],
                mode="lines", name="Beban Aktual (kW)", line=dict(color="#0F172A", width=2)
            ))
            fig_a.add_trace(go.Scattergl(
                x=sub_a["Step"], y=sub_a[f"Pred_Z{z_num}_kW"],
                mode="lines", name="Prediksi Model A (Baseline)", line=dict(color="#0284C7", width=1.8, dash="dash")
            ))
            fig_a.update_layout(
                title=f"Forecasting {pilih_zona_a} — Model A (Seed {pilih_seed_a})",
                xaxis_title="Langkah Waktu Uji (Interval 10 Menit)", yaxis_title="Konsumsi Daya (kW)",
                plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=420,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_a, use_container_width=True)

            with st.expander(f"Lihat Ringkasan Semua Zona (Zone 1, 2, 3) — Seed {pilih_seed_a}", expanded=False):
                for z_i in range(1, 4):
                    fig_z = go.Figure()
                    fig_z.add_trace(go.Scattergl(
                        x=sub_a["Step"], y=sub_a[f"Actual_Z{z_i}_kW"],
                        mode="lines", name="Beban Aktual", line=dict(color="#0F172A", width=1.8)
                    ))
                    fig_z.add_trace(go.Scattergl(
                        x=sub_a["Step"], y=sub_a[f"Pred_Z{z_i}_kW"],
                        mode="lines", name="Prediksi Model A", line=dict(color="#0284C7", width=1.6, dash="dash")
                    ))
                    fig_z.update_layout(
                        title=f"Zone {z_i} — Seed {pilih_seed_a}",
                        xaxis_title="Langkah Waktu Uji", yaxis_title="Daya (kW)",
                        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=300,
                        margin=dict(l=20, r=20, t=40, b=20)
                    )
                    st.plotly_chart(fig_z, use_container_width=True)
        else:
            st.warning("Data prediksi Model A belum tersedia. Silakan unggah `forecast_model_A_all_seeds.csv` di atas.")

    with tab2:
        st.markdown("#### Tabel Metrik Evaluasi Multi-Seed Model A")
        if df_ev_a is not None:
            st.dataframe(df_ev_a, use_container_width=True, hide_index=True)
            if "Seed" in df_ev_a.columns and "Test_RMSE_kW" in df_ev_a.columns:
                df_ev_a_plot = df_ev_a.copy()
                df_ev_a_plot["Seed"] = df_ev_a_plot["Seed"].astype(str)
                fig_ev_a = px.bar(
                    df_ev_a_plot, x="Seed", y="Test_RMSE_kW", text_auto=".2f",
                    color_discrete_sequence=["#0284C7"],
                    title="Konsistensi Test RMSE (kW) Model A Lintas Seed"
                )
                fig_ev_a.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=360)
                st.plotly_chart(fig_ev_a, use_container_width=True)
        else:
            st.info("Parameter Manual Baseline: Hidden Units = 64 | Sequence Length = 144 | Learning Rate = 0.001 | 18 Fitur Penuh.")

# ==============================================================================
# HALAMAN 02: MODEL B (GA + RNN)
# ==============================================================================
elif menu_aktif == "02  Model B (GA + RNN)":
    sub1, sub2, sub3, sub4 = st.tabs([
        "Grafik Forecasting (Dengan vs Tanpa Eliminasi)",
        "Perbandingan Metrik Semua Seed",
        "Evolusi Konvergensi GA per Generasi",
        "Populasi Kromosom Awal & Akhir"
    ])

    df_fc_elim = normalisasi_df_forecast(art.get("fc_b_elim"))
    df_fc_no_elim = normalisasi_df_forecast(art.get("fc_b_no_elim"))
    df_b_elim = art.get("eval_b_elim")
    df_b_no_elim = art.get("eval_b_no_elim")
    df_ga_conv = art.get("ga_conv_all")
    df_ga_log = art.get("ga_log_all")
    df_ga_init = art.get("ga_pop_init")
    df_ga_final = art.get("ga_pop_final")

    if df_fc_elim is None or df_fc_no_elim is None:
        with st.expander("Unggah File Prediksi Model B (Otomatis Tersimpan Selama Sesi Aktif)", expanded=True):
            if df_fc_elim is None:
                df_fc_elim = normalisasi_df_forecast(persistent_uploader(
                    "1. Prediksi Dengan Eliminasi (forecast_model_B_dengan_eliminasi_all_seeds.csv)",
                    "forecast_model_B_dengan_eliminasi_all_seeds.csv", "ub_elim"
                ))
            if df_fc_no_elim is None:
                df_fc_no_elim = normalisasi_df_forecast(persistent_uploader(
                    "2. Prediksi Tanpa Eliminasi (forecast_model_B_tanpa_eliminasi_all_seeds.csv)",
                    "forecast_model_B_tanpa_eliminasi_all_seeds.csv", "ub_noelim"
                ))

    with sub1:
        st.markdown("#### Grafik Hasil Forecasting Daya: Dengan Eliminasi vs Tanpa Eliminasi")
        if df_fc_elim is not None or df_fc_no_elim is not None:
            seeds_e = df_fc_elim["Seed"].unique().tolist() if df_fc_elim is not None else []
            seeds_ne = df_fc_no_elim["Seed"].unique().tolist() if df_fc_no_elim is not None else []
            avail_seeds = sorted(list(set(seeds_e + seeds_ne)))

            ctrl1, ctrl2, ctrl3 = st.columns([1, 1, 1.4])
            pilih_seed_b = ctrl1.selectbox("Pilih Seed Eksperimen:", avail_seeds, key="b_ga_seed_sel")
            pilih_zona_b = ctrl2.selectbox("Pilih Zona Distribusi:", ["Zone 1", "Zone 2", "Zone 3"], key="b_ga_zona_sel")
            mode_tampil = ctrl3.radio(
                "Tata Letak Grafik:",
                ["Gabungan Overlay (1 Grafik)", "Susun ke Bawah (Terpisah)"],
                horizontal=True, key="b_layout_rad"
            )
            z_num = pilih_zona_b.split(" ")[1]

            ref_df = df_fc_elim if df_fc_elim is not None else df_fc_no_elim
            len_seed = len(ref_df[ref_df["Seed"] == pilih_seed_b])
            start_idx, win_size = render_window_controls(len_seed, "mod_b_comp")

            if mode_tampil == "Susun ke Bawah (Terpisah)":
                st.markdown(f"**1. Varian Dengan Eliminasi Fitur GA (10 Fitur) — {pilih_zona_b} (Seed {pilih_seed_b})**")
                if df_fc_elim is not None and pilih_seed_b in df_fc_elim["Seed"].values:
                    sub_e = slice_window_ringan(df_fc_elim[df_fc_elim["Seed"] == pilih_seed_b], start_idx, win_size)
                    fig_e = go.Figure()
                    fig_e.add_trace(go.Scattergl(
                        x=sub_e["Step"], y=sub_e[f"Actual_Z{z_num}_kW"],
                        mode="lines", name="Beban Aktual (kW)", line=dict(color="#0F172A", width=2)
                    ))
                    fig_e.add_trace(go.Scattergl(
                        x=sub_e["Step"], y=sub_e[f"Pred_Z{z_num}_kW"],
                        mode="lines", name="Prediksi Dengan Eliminasi GA", line=dict(color="#0284C7", width=1.8, dash="dash")
                    ))
                    fig_e.update_layout(
                        xaxis_title="Langkah Waktu Uji (10 Menit)", yaxis_title="Daya (kW)",
                        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=380,
                        margin=dict(l=20, r=20, t=30, b=20)
                    )
                    st.plotly_chart(fig_e, use_container_width=True)

                st.markdown(f"**2. Varian Tanpa Eliminasi Fitur (18 Fitur Penuh) — {pilih_zona_b} (Seed {pilih_seed_b})**")
                if df_fc_no_elim is not None and pilih_seed_b in df_fc_no_elim["Seed"].values:
                    sub_ne = slice_window_ringan(df_fc_no_elim[df_fc_no_elim["Seed"] == pilih_seed_b], start_idx, win_size)
                    fig_ne = go.Figure()
                    fig_ne.add_trace(go.Scattergl(
                        x=sub_ne["Step"], y=sub_ne[f"Actual_Z{z_num}_kW"],
                        mode="lines", name="Beban Aktual (kW)", line=dict(color="#0F172A", width=2)
                    ))
                    fig_ne.add_trace(go.Scattergl(
                        x=sub_ne["Step"], y=sub_ne[f"Pred_Z{z_num}_kW"],
                        mode="lines", name="Prediksi Tanpa Eliminasi", line=dict(color="#D97706", width=1.8, dash="dash")
                    ))
                    fig_ne.update_layout(
                        xaxis_title="Langkah Waktu Uji (10 Menit)", yaxis_title="Daya (kW)",
                        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=380,
                        margin=dict(l=20, r=20, t=30, b=20)
                    )
                    st.plotly_chart(fig_ne, use_container_width=True)
            else:
                fig_ov = go.Figure()
                base_df = df_fc_elim if df_fc_elim is not None else df_fc_no_elim
                sub_base = slice_window_ringan(base_df[base_df["Seed"] == pilih_seed_b], start_idx, win_size)
                fig_ov.add_trace(go.Scattergl(
                    x=sub_base["Step"], y=sub_base[f"Actual_Z{z_num}_kW"],
                    mode="lines", name="Beban Aktual (kW)", line=dict(color="#0F172A", width=2.2)
                ))
                if df_fc_elim is not None and pilih_seed_b in df_fc_elim["Seed"].values:
                    sub_e = slice_window_ringan(df_fc_elim[df_fc_elim["Seed"] == pilih_seed_b], start_idx, win_size)
                    fig_ov.add_trace(go.Scattergl(
                        x=sub_e["Step"], y=sub_e[f"Pred_Z{z_num}_kW"],
                        mode="lines", name="Prediksi Dengan Eliminasi (10 Fitur GA)", line=dict(color="#0284C7", width=1.8, dash="dash")
                    ))
                if df_fc_no_elim is not None and pilih_seed_b in df_fc_no_elim["Seed"].values:
                    sub_ne = slice_window_ringan(df_fc_no_elim[df_fc_no_elim["Seed"] == pilih_seed_b], start_idx, win_size)
                    fig_ov.add_trace(go.Scattergl(
                        x=sub_ne["Step"], y=sub_ne[f"Pred_Z{z_num}_kW"],
                        mode="lines", name="Prediksi Tanpa Eliminasi (18 Fitur)", line=dict(color="#D97706", width=1.8, dash="dot")
                    ))
                fig_ov.update_layout(
                    title=f"Perbandingan Kurva Forecasting {pilih_zona_b} — Seed {pilih_seed_b}",
                    xaxis_title="Langkah Waktu Uji (10 Menit)", yaxis_title="Konsumsi Daya (kW)",
                    plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=420
                )
                st.plotly_chart(fig_ov, use_container_width=True)

            with st.expander(f"Lihat Ringkasan Semua Zona (Zone 1, 2, 3) — Seed {pilih_seed_b}", expanded=False):
                for z_i in range(1, 4):
                    fig_zb = go.Figure()
                    b_df = df_fc_elim if df_fc_elim is not None else df_fc_no_elim
                    s_b = slice_window_ringan(b_df[b_df["Seed"] == pilih_seed_b], start_idx, win_size)
                    fig_zb.add_trace(go.Scattergl(x=s_b["Step"], y=s_b[f"Actual_Z{z_i}_kW"], mode="lines", name="Aktual", line=dict(color="#0F172A", width=1.8)))
                    if df_fc_elim is not None and pilih_seed_b in df_fc_elim["Seed"].values:
                        s_e = slice_window_ringan(df_fc_elim[df_fc_elim["Seed"] == pilih_seed_b], start_idx, win_size)
                        fig_zb.add_trace(go.Scattergl(x=s_e["Step"], y=s_e[f"Pred_Z{z_i}_kW"], mode="lines", name="Dengan Eliminasi", line=dict(color="#0284C7", width=1.6, dash="dash")))
                    if df_fc_no_elim is not None and pilih_seed_b in df_fc_no_elim["Seed"].values:
                        s_ne = slice_window_ringan(df_fc_no_elim[df_fc_no_elim["Seed"] == pilih_seed_b], start_idx, win_size)
                        fig_zb.add_trace(go.Scattergl(x=s_ne["Step"], y=s_ne[f"Pred_Z{z_i}_kW"], mode="lines", name="Tanpa Eliminasi", line=dict(color="#D97706", width=1.6, dash="dot")))
                    fig_zb.update_layout(
                        title=f"Zone {z_i} — Seed {pilih_seed_b}",
                        xaxis_title="Langkah Waktu Uji", yaxis_title="Daya (kW)",
                        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=320,
                        margin=dict(l=20, r=20, t=40, b=20)
                    )
                    st.plotly_chart(fig_zb, use_container_width=True)
        else:
            st.warning("Unggah file prediksi Model B melalui panel di atas untuk menampilkan grafik.")

    with sub2:
        st.markdown("#### Evaluasi Multi-Seed: Dengan Eliminasi GA vs Tanpa Eliminasi")
        if df_b_elim is not None and df_b_no_elim is not None:
            df_b_comb = pd.concat([df_b_elim, df_b_no_elim], ignore_index=True)
            kolom_tampil = [c for c in ["Varian", "Seed", "Jumlah_Fitur", "Test_RMSE_kW", "Test_MAE_kW", "Test_R2"] if c in df_b_comb.columns]
            st.dataframe(df_b_comb[kolom_tampil], use_container_width=True, hide_index=True)

            df_b_plot = df_b_comb.copy()
            df_b_plot["Seed"] = df_b_plot["Seed"].astype(str)
            fig_b_comp = px.bar(
                df_b_plot, x="Seed", y="Test_RMSE_kW", color="Varian", barmode="group",
                text_auto=".2f", color_discrete_sequence=["#0284C7", "#D97706"],
                title="Perbandingan Error Prediksi Test RMSE (kW) Lintas Seed"
            )
            fig_b_comp.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=400)
            st.plotly_chart(fig_b_comp, use_container_width=True)

            if "Fitur_Terpilih" in df_b_elim.columns:
                st.markdown("##### Rincian Fitur Terpilih & Tereliminasi per Seed")
                for _, row in df_b_elim.iterrows():
                    with st.expander(f"Seed {row['Seed']} — {row['Jumlah_Fitur']} Fitur Terpilih (Test RMSE: {row['Test_RMSE_kW']} kW)"):
                        st.write(f"**Fitur Terpilih:** {row['Fitur_Terpilih']}")
                        if "Fitur_Dieliminasi" in row:
                            st.write(f"**Fitur Dieliminasi:** {row['Fitur_Dieliminasi']}")
        else:
            st.info("File `eval_model_B_dengan_eliminasi_all_seeds.csv` dan `eval_model_B_tanpa_eliminasi_all_seeds.csv` belum tersedia.")

    with sub3:
        st.markdown("#### Jejak Evolusi Fitness Genetic Algorithm (15 Generasi)")
        if df_ga_conv is not None:
            df_ga_conv_plot = df_ga_conv.copy()
            df_ga_conv_plot["Seed"] = df_ga_conv_plot["Seed"].astype(str)
            fig_conv = px.line(
                df_ga_conv_plot, x="Generasi", y="Best_Fitness", color="Seed", markers=True,
                title="Penurunan Best Fitness (Validation MSE) per Generasi Lintas Seed"
            )
            fig_conv.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=400)
            st.plotly_chart(fig_conv, use_container_width=True)

        if df_ga_log is not None:
            st.markdown("##### Log Evaluasi Kromosom Lengkap per Generasi")
            seed_log = st.selectbox("Filter Log Generasi berdasarkan Seed:", sorted(df_ga_log["Seed"].unique()), key="ga_log_s")
            st.dataframe(df_ga_log[df_ga_log["Seed"] == seed_log], use_container_width=True, hide_index=True)

    with sub4:
        st.markdown("#### Perbandingan Populasi Kromosom Awal (Gen 0) vs Populasi Akhir (Gen 15)")
        if df_ga_init is not None and df_ga_final is not None:
            seed_pop = st.selectbox("Pilih Seed untuk Inspeksi Populasi:", sorted(df_ga_init["Seed"].unique()), key="ga_pop_s")
            c_init, c_fin = st.columns(2)
            with c_init:
                st.markdown("**Populasi Awal (Inisialisasi Acak)**")
                st.dataframe(df_ga_init[df_ga_init["Seed"] == seed_pop], use_container_width=True, hide_index=True)
            with c_fin:
                st.markdown("**Populasi Akhir (Hasil Seleksi, Crossover & Mutasi)**")
                st.dataframe(df_ga_final[df_ga_final["Seed"] == seed_pop], use_container_width=True, hide_index=True)
        else:
            st.info("Data populasi kromosom awal dan akhir belum dimuat.")

# ==============================================================================
# HALAMAN 03: MODEL C (PSO + RNN)
# ==============================================================================
elif menu_aktif == "03  Model C (PSO + RNN)":
    tab1, tab2 = st.tabs(["Grafik Hasil Forecasting Model C", "Evaluasi & Hyperparameter PSO"])

    df_fc_c = normalisasi_df_forecast(art.get("fc_c_all"))
    df_ev_c = art.get("eval_c_all")

    if df_fc_c is None or df_ev_c is None:
        with st.expander("Unggah File CSV Model C (Otomatis Tersimpan Selama Sesi Aktif)", expanded=True):
            if df_fc_c is None:
                df_fc_c = normalisasi_df_forecast(persistent_uploader(
                    "Unggah forecast_model_C_all_seeds.csv", "forecast_model_C_all_seeds.csv", "up_c_fc"
                ))
            if df_ev_c is None:
                df_ev_c = persistent_uploader(
                    "Unggah eval_model_C_all_seeds.csv", "eval_model_C_all_seeds.csv", "up_c_ev"
                )

    with tab1:
        st.markdown("#### Kurva Prediksi vs Beban Aktual — Model C (PSO + RNN 18 Fitur Penuh)")
        if df_fc_c is not None:
            c1, c2 = st.columns([1, 1])
            seeds_c = sorted(df_fc_c["Seed"].unique().tolist())
            pilih_seed_c = c1.selectbox("Pilih Seed Eksperimen:", seeds_c, key="c_seed_sel")
            pilih_zona_c = c2.selectbox("Pilih Zona Distribusi:", ["Zone 1", "Zone 2", "Zone 3"], key="c_zona_sel")
            z_num = pilih_zona_c.split(" ")[1]

            df_c_seed = df_fc_c[df_fc_c["Seed"] == pilih_seed_c].reset_index(drop=True)
            start_idx, win_size = render_window_controls(len(df_c_seed), "mod_c")
            sub_c = slice_window_ringan(df_c_seed, start_idx, win_size)

            fig_c = go.Figure()
            fig_c.add_trace(go.Scattergl(
                x=sub_c["Step"], y=sub_c[f"Actual_Z{z_num}_kW"],
                mode="lines", name="Beban Aktual (kW)", line=dict(color="#0F172A", width=2)
            ))
            fig_c.add_trace(go.Scattergl(
                x=sub_c["Step"], y=sub_c[f"Pred_Z{z_num}_kW"],
                mode="lines", name="Prediksi Model C (PSO + RNN)", line=dict(color="#0D9488", width=1.8, dash="dash")
            ))
            fig_c.update_layout(
                title=f"Forecasting {pilih_zona_c} — Model C (Seed {pilih_seed_c})",
                xaxis_title="Langkah Waktu Uji (Interval 10 Menit)", yaxis_title="Konsumsi Daya (kW)",
                plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=420,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_c, use_container_width=True)

            with st.expander(f"Lihat Ringkasan Semua Zona (Zone 1, 2, 3) — Seed {pilih_seed_c}", expanded=False):
                for z_i in range(1, 4):
                    fig_z = go.Figure()
                    fig_z.add_trace(go.Scattergl(
                        x=sub_c["Step"], y=sub_c[f"Actual_Z{z_i}_kW"],
                        mode="lines", name="Beban Aktual", line=dict(color="#0F172A", width=1.8)
                    ))
                    fig_z.add_trace(go.Scattergl(
                        x=sub_c["Step"], y=sub_c[f"Pred_Z{z_i}_kW"],
                        mode="lines", name="Prediksi Model C", line=dict(color="#0D9488", width=1.6, dash="dash")
                    ))
                    fig_z.update_layout(
                        title=f"Zone {z_i} — Seed {pilih_seed_c}",
                        xaxis_title="Langkah Waktu Uji", yaxis_title="Daya (kW)",
                        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=300,
                        margin=dict(l=20, r=20, t=40, b=20)
                    )
                    st.plotly_chart(fig_z, use_container_width=True)
        else:
            st.warning("Data prediksi Model C belum tersedia. Silakan unggah `forecast_model_C_all_seeds.csv` di atas.")

    with tab2:
        st.markdown("#### Tabel Metrik Evaluasi Multi-Seed & Konfigurasi Optimal PSO (Model C)")
        if df_ev_c is not None:
            st.dataframe(df_ev_c, use_container_width=True, hide_index=True)
            if "Seed" in df_ev_c.columns and "Test_RMSE_kW" in df_ev_c.columns:
                df_ev_c_plot = df_ev_c.copy()
                df_ev_c_plot["Seed"] = df_ev_c_plot["Seed"].astype(str)
                fig_ev_c = px.bar(
                    df_ev_c_plot, x="Seed", y="Test_RMSE_kW", text_auto=".2f",
                    color_discrete_sequence=["#0D9488"],
                    title="Konsistensi Test RMSE (kW) Model C Lintas Seed"
                )
                fig_ev_c.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=360)
                st.plotly_chart(fig_ev_c, use_container_width=True)
        else:
            st.info("Konfigurasi Optimal PSO pada 18 Fitur Penuh: Hidden Units = 96 | Sequence Length = 144 | Learning Rate = 0.002065 | Test RMSE = 879,75 kW.")

# ==============================================================================
# HALAMAN 04: MODEL D (GA + PSO + RNN) — LENGKAP SEPERTI MENU 02 MODEL B
# ==============================================================================
elif menu_aktif == "04  Model D (GA + PSO + RNN)":
    sub1, sub2, sub3, sub4 = st.tabs([
        "Grafik Forecasting (Dengan vs Tanpa Eliminasi)",
        "Perbandingan Metrik Semua Seed",
        "Detail Fitur Terpilih & Tereliminasi",
        "Matriks Perbandingan 4 Model"
    ])

    df_fc_d_elim = normalisasi_df_forecast(art.get("fc_d_elim"))
    df_fc_d_no_elim = normalisasi_df_forecast(art.get("fc_d_no_elim"))
    df_d_eval = art.get("eval_d_all")

    if df_fc_d_elim is None or df_fc_d_no_elim is None or df_d_eval is None:
        with st.expander("Unggah File CSV Model D (Otomatis Tersimpan Selama Sesi Aktif)", expanded=True):
            st.caption("Unggah file varian Dengan Eliminasi (GA+PSO+RNN) dan Tanpa Eliminasi (PSO+RNN 18 Fitur):")
            if df_fc_d_elim is None:
                df_fc_d_elim = normalisasi_df_forecast(persistent_uploader(
                    "1. Prediksi Dengan Eliminasi (forecast_model_D_dengan_eliminasi_all_seeds.csv)",
                    "forecast_model_D_dengan_eliminasi_all_seeds.csv", "ud_elim_fc"
                ))
            if df_fc_d_no_elim is None:
                df_fc_d_no_elim = normalisasi_df_forecast(persistent_uploader(
                    "2. Prediksi Tanpa Eliminasi (forecast_model_D_tanpa_eliminasi_all_seeds.csv)",
                    "forecast_model_D_tanpa_eliminasi_all_seeds.csv", "ud_noelim_fc"
                ))
            if df_d_eval is None:
                fd3 = persistent_uploader(
                    "3. Metrik Dengan Eliminasi (eval_model_D_dengan_eliminasi_all_seeds.csv)",
                    "eval_model_D_dengan_eliminasi_all_seeds.csv", "ud_elim_ev"
                )
                fd4 = persistent_uploader(
                    "4. Metrik Tanpa Eliminasi (eval_model_D_tanpa_eliminasi_all_seeds.csv)",
                    "eval_model_D_tanpa_eliminasi_all_seeds.csv", "ud_noelim_ev"
                )
                eval_d_up = [d for d in [fd3, fd4] if d is not None]
                if eval_d_up:
                    df_d_eval = pd.concat(eval_d_up, ignore_index=True)

    with sub1:
        st.markdown("#### Grafik Hasil Forecasting Daya Model D: Dengan Eliminasi vs Tanpa Eliminasi")
        if df_fc_d_elim is not None or df_fc_d_no_elim is not None:
            seeds_de = df_fc_d_elim["Seed"].unique().tolist() if df_fc_d_elim is not None else []
            seeds_dne = df_fc_d_no_elim["Seed"].unique().tolist() if df_fc_d_no_elim is not None else []
            avail_seeds_d = sorted(list(set(seeds_de + seeds_dne)))

            ctrl1, ctrl2, ctrl3 = st.columns([1, 1, 1.4])
            pilih_seed_d = ctrl1.selectbox("Pilih Seed Eksperimen:", avail_seeds_d, key="d_ga_seed_sel")
            pilih_zona_d = ctrl2.selectbox("Pilih Zona Distribusi:", ["Zone 1", "Zone 2", "Zone 3"], key="d_ga_zona_sel")
            mode_tampil_d = ctrl3.radio(
                "Tata Letak Grafik:",
                ["Gabungan Overlay (1 Grafik)", "Susun ke Bawah (Terpisah)"],
                horizontal=True, key="d_layout_rad"
            )
            z_num = pilih_zona_d.split(" ")[1]

            ref_df_d = df_fc_d_elim if df_fc_d_elim is not None else df_fc_d_no_elim
            len_seed_d = len(ref_df_d[ref_df_d["Seed"] == pilih_seed_d])
            start_idx_d, win_size_d = render_window_controls(len_seed_d, "mod_d_comp")

            if mode_tampil_d == "Susun ke Bawah (Terpisah)":
                st.markdown(f"**1. Varian Dengan Eliminasi (GA + PSO + RNN, 10 Fitur) — {pilih_zona_d} (Seed {pilih_seed_d})**")
                if df_fc_d_elim is not None and pilih_seed_d in df_fc_d_elim["Seed"].values:
                    sub_de = slice_window_ringan(df_fc_d_elim[df_fc_d_elim["Seed"] == pilih_seed_d], start_idx_d, win_size_d)
                    fig_de = go.Figure()
                    fig_de.add_trace(go.Scattergl(
                        x=sub_de["Step"], y=sub_de[f"Actual_Z{z_num}_kW"],
                        mode="lines", name="Beban Aktual (kW)", line=dict(color="#0F172A", width=2)
                    ))
                    fig_de.add_trace(go.Scattergl(
                        x=sub_de["Step"], y=sub_de[f"Pred_Z{z_num}_kW"],
                        mode="lines", name="Prediksi Dengan Eliminasi (GA + PSO)", line=dict(color="#0284C7", width=1.8, dash="dash")
                    ))
                    fig_de.update_layout(
                        xaxis_title="Langkah Waktu Uji (10 Menit)", yaxis_title="Daya (kW)",
                        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=380,
                        margin=dict(l=20, r=20, t=30, b=20)
                    )
                    st.plotly_chart(fig_de, use_container_width=True)

                st.markdown(f"**2. Varian Tanpa Eliminasi (PSO + RNN, 18 Fitur Penuh) — {pilih_zona_d} (Seed {pilih_seed_d})**")
                if df_fc_d_no_elim is not None and pilih_seed_d in df_fc_d_no_elim["Seed"].values:
                    sub_dne = slice_window_ringan(df_fc_d_no_elim[df_fc_d_no_elim["Seed"] == pilih_seed_d], start_idx_d, win_size_d)
                    fig_dne = go.Figure()
                    fig_dne.add_trace(go.Scattergl(
                        x=sub_dne["Step"], y=sub_dne[f"Actual_Z{z_num}_kW"],
                        mode="lines", name="Beban Aktual (kW)", line=dict(color="#0F172A", width=2)
                    ))
                    fig_dne.add_trace(go.Scattergl(
                        x=sub_dne["Step"], y=sub_dne[f"Pred_Z{z_num}_kW"],
                        mode="lines", name="Prediksi Tanpa Eliminasi (PSO 18 Fitur)", line=dict(color="#D97706", width=1.8, dash="dash")
                    ))
                    fig_dne.update_layout(
                        xaxis_title="Langkah Waktu Uji (10 Menit)", yaxis_title="Daya (kW)",
                        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=380,
                        margin=dict(l=20, r=20, t=30, b=20)
                    )
                    st.plotly_chart(fig_dne, use_container_width=True)
            else:
                fig_ov_d = go.Figure()
                base_df_d = df_fc_d_elim if df_fc_d_elim is not None else df_fc_d_no_elim
                sub_base_d = slice_window_ringan(base_df_d[base_df_d["Seed"] == pilih_seed_d], start_idx_d, win_size_d)
                fig_ov_d.add_trace(go.Scattergl(
                    x=sub_base_d["Step"], y=sub_base_d[f"Actual_Z{z_num}_kW"],
                    mode="lines", name="Beban Aktual (kW)", line=dict(color="#0F172A", width=2.2)
                ))
                if df_fc_d_elim is not None and pilih_seed_d in df_fc_d_elim["Seed"].values:
                    sub_de = slice_window_ringan(df_fc_d_elim[df_fc_d_elim["Seed"] == pilih_seed_d], start_idx_d, win_size_d)
                    fig_ov_d.add_trace(go.Scattergl(
                        x=sub_de["Step"], y=sub_de[f"Pred_Z{z_num}_kW"],
                        mode="lines", name="Prediksi Dengan Eliminasi (10 Fitur GA)", line=dict(color="#0284C7", width=1.8, dash="dash")
                    ))
                if df_fc_d_no_elim is not None and pilih_seed_d in df_fc_d_no_elim["Seed"].values:
                    sub_dne = slice_window_ringan(df_fc_d_no_elim[df_fc_d_no_elim["Seed"] == pilih_seed_d], start_idx_d, win_size_d)
                    fig_ov_d.add_trace(go.Scattergl(
                        x=sub_dne["Step"], y=sub_dne[f"Pred_Z{z_num}_kW"],
                        mode="lines", name="Prediksi Tanpa Eliminasi (18 Fitur)", line=dict(color="#D97706", width=1.8, dash="dot")
                    ))
                fig_ov_d.update_layout(
                    title=f"Perbandingan Kurva Forecasting Model D {pilih_zona_d} — Seed {pilih_seed_d}",
                    xaxis_title="Langkah Waktu Uji (10 Menit)", yaxis_title="Konsumsi Daya (kW)",
                    plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=420
                )
                st.plotly_chart(fig_ov_d, use_container_width=True)

            with st.expander(f"Lihat Ringkasan Semua Zona (Zone 1, 2, 3) — Seed {pilih_seed_d}", expanded=False):
                for z_i in range(1, 4):
                    fig_zd = go.Figure()
                    b_df_d = df_fc_d_elim if df_fc_d_elim is not None else df_fc_d_no_elim
                    s_bd = slice_window_ringan(b_df_d[b_df_d["Seed"] == pilih_seed_d], start_idx_d, win_size_d)
                    fig_zd.add_trace(go.Scattergl(x=s_bd["Step"], y=s_bd[f"Actual_Z{z_i}_kW"], mode="lines", name="Aktual", line=dict(color="#0F172A", width=1.8)))
                    if df_fc_d_elim is not None and pilih_seed_d in df_fc_d_elim["Seed"].values:
                        s_de = slice_window_ringan(df_fc_d_elim[df_fc_d_elim["Seed"] == pilih_seed_d], start_idx_d, win_size_d)
                        fig_zd.add_trace(go.Scattergl(x=s_de["Step"], y=s_de[f"Pred_Z{z_i}_kW"], mode="lines", name="Dengan Eliminasi", line=dict(color="#0284C7", width=1.6, dash="dash")))
                    if df_fc_d_no_elim is not None and pilih_seed_d in df_fc_d_no_elim["Seed"].values:
                        s_dne = slice_window_ringan(df_fc_d_no_elim[df_fc_d_no_elim["Seed"] == pilih_seed_d], start_idx_d, win_size_d)
                        fig_zd.add_trace(go.Scattergl(x=s_dne["Step"], y=s_dne[f"Pred_Z{z_i}_kW"], mode="lines", name="Tanpa Eliminasi", line=dict(color="#D97706", width=1.6, dash="dot")))
                    fig_zd.update_layout(
                        title=f"Zone {z_i} — Seed {pilih_seed_d}",
                        xaxis_title="Langkah Waktu Uji", yaxis_title="Daya (kW)",
                        plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=320,
                        margin=dict(l=20, r=20, t=40, b=20)
                    )
                    st.plotly_chart(fig_zd, use_container_width=True)
        else:
            st.warning("Unggah file `forecast_model_D_dengan_eliminasi_all_seeds.csv` dan `forecast_model_D_tanpa_eliminasi_all_seeds.csv` melalui panel di atas.")

    with sub2:
        st.markdown("#### Evaluasi Model D: Dengan Eliminasi vs Tanpa Eliminasi")
        if df_d_eval is not None:
            kolom_tampil = [c for c in ["Varian", "Seed", "Jumlah_Fitur", "Hidden_Units", "Sequence_Length", "Learning_Rate", "Test_RMSE_kW", "Test_MAE_kW", "Test_R2"] if c in df_d_eval.columns]
            st.dataframe(df_d_eval[kolom_tampil], use_container_width=True, hide_index=True)

            df_d_plot = df_d_eval.copy()
            df_d_plot["Seed"] = df_d_plot["Seed"].astype(str)
            fig_d_comp = px.bar(
                df_d_plot, x="Seed", y="Test_RMSE_kW", color="Varian", barmode="group",
                text_auto=".2f", color_discrete_sequence=["#0284C7", "#D97706"],
                title="Perbandingan Error Prediksi Test RMSE (kW) Model D: Dengan vs Tanpa Eliminasi"
            )
            fig_d_comp.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=400)
            st.plotly_chart(fig_d_comp, use_container_width=True)
        else:
            st.info("File `eval_model_D_dengan_eliminasi_all_seeds.csv` dan `eval_model_D_tanpa_eliminasi_all_seeds.csv` belum tersedia.")

    with sub3:
        st.markdown("#### Rincian Fitur Terpilih & Tereliminasi per Varian Model D")
        if df_d_eval is not None and "Fitur_Terpilih" in df_d_eval.columns:
            for _, row in df_d_eval.iterrows():
                with st.expander(f"{row['Varian']} — Seed {row['Seed']} ({row['Jumlah_Fitur']}/18 Fitur | RMSE: {row['Test_RMSE_kW']} kW)"):
                    st.write(f"**Fitur Terpilih ({row['Jumlah_Fitur']}):** {row['Fitur_Terpilih']}")
                    if "Fitur_Dieliminasi" in row:
                        st.write(f"**Fitur Dieliminasi:** {row['Fitur_Dieliminasi']}")
        else:
            st.info("Rincian fitur akan otomatis muncul setelah file evaluasi CSV diunggah.")

    with sub4:
        st.markdown("#### Komparasi Objektif 4 Konfigurasi Eksperimen (Protokol W14)")
        df_comp = pd.DataFrame([
            {"Model": "Model A (Baseline RNN)", "Fitur": 18, "Hyperparameter": "Manual (64 / 144 / 0.001)", "Test MAE (kW)": 755.74, "Test RMSE (kW)": 1000.29, "Test R²": 0.9477},
            {"Model": "Model B (GA + RNN)", "Fitur": 10, "Hyperparameter": "Manual (64 / 144 / 0.001)", "Test MAE (kW)": 1692.47, "Test RMSE (kW)": 1976.66, "Test R²": 0.8295},
            {"Model": "Model C / D Tanpa Eliminasi (PSO + RNN)", "Fitur": 18, "Hyperparameter": "Tuned PSO (96 / 144 / 0.002065)", "Test MAE (kW)": 685.02, "Test RMSE (kW)": 879.75, "Test R²": 0.9636},
            {"Model": "Model D Dengan Eliminasi (GA + PSO + RNN)", "Fitur": 10, "Hyperparameter": "Tuned PSO (64 / 144 / 0.001361)", "Test MAE (kW)": 1562.21, "Test RMSE (kW)": 1838.35, "Test R²": 0.8456},
        ])
        st.dataframe(df_comp, use_container_width=True, hide_index=True)

        fig_comp = px.bar(
            df_comp, x="Model", y="Test RMSE (kW)", text_auto=".2f",
            color="Model", color_discrete_sequence=["#94A3B8", "#64748B", "#0D9488", "#0284C7"],
            title="Perbandingan Error Prediksi Test RMSE Antar Model (kW)"
        )
        fig_comp.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", showlegend=False, height=380)
        st.plotly_chart(fig_comp, use_container_width=True)
