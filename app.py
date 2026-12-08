import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ==============================================================================
# 1. KONFIGURASI HALAMAN & TEMA WARNA PROFESIONAL (COOL SLATE & SOFT ICE)
# ==============================================================================
st.set_page_config(
    page_title="Smart City Load Forecasting | Tetouan City",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Latar belakang utama lembut di mata */
    .stApp {
        background-color: #F4F7FA;
        color: #1E293B;
    }

    /* Styling Sidebar Kiri (Deep Slate Navy) */
    [data-testid="stSidebar"] {
        background-color: #1E293B;
        border-right: 1px solid #334155;
    }
    [data-testid="stSidebar"] * {
        color: #F1F5F9 !important;
    }
    [data-testid="stSidebar"] .stSelectbox > div > div {
        background-color: #0F172A !important;
        border: 1px solid #475569 !important;
        color: #F8FAFC !important;
    }

    /* Kartu KPI Header Dinamis */
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0284C7;
        border-radius: 8px;
        padding: 16px 20px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 12px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 22px;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 2px;
    }
    .kpi-sub {
        font-size: 12px;
        color: #0284C7;
        font-weight: 500;
    }

    /* Styling Tab Tengah agar lebih bersih dan tegas */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #E2E8F0;
        padding: 6px;
        border-radius: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 6px;
        color: #475569;
        font-weight: 600;
        padding: 8px 16px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #0284C7 !important;
        box-shadow: 0 1px 2px rgba(0,0,0,0.06);
    }

    /* Kontainer Panel Konten */
    .content-box {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 20px;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 2. PEMUATAN DATA, ARTEFAK EKSPERIMEN & FUNGSI INFERENSI FUZZY MAMDANI
# ==============================================================================
@st.cache_data
def load_dataset():
    url = "https://raw.githubusercontent.com/04231073/Smart_City_MultiZone_Load_Forecasting/refs/heads/main/Tetuan%20City%20power%20consumption.csv"
    if os.path.exists("Tetuan City power consumption.csv"):
        df = pd.read_csv("Tetuan City power consumption.csv")
    else:
        df = pd.read_csv(url)
    df.columns = df.columns.str.replace(r"\s+", " ", regex=True).str.strip()
    df["DateTime"] = pd.to_datetime(df["DateTime"])
    return df.sort_values("DateTime").reset_index(drop=True)

@st.cache_data
def load_artifacts():
    artifacts = {}
    if os.path.exists("model_D_config.json"):
        with open("model_D_config.json", "r") as f:
            artifacts["config_d"] = json.load(f)
    if os.path.exists("pso_d_convergence.csv"):
        artifacts["pso_conv"] = pd.read_csv("pso_d_convergence.csv")
    if os.path.exists("eval_model_D.csv"):
        artifacts["eval_d"] = pd.read_csv("eval_model_D.csv")
    if os.path.exists("eval_model_D_per_zona.csv"):
        artifacts["zona_d"] = pd.read_csv("eval_model_D_per_zona.csv")
    return artifacts

def hitung_fis_mamdani(total_beban, suhu):
    """
    Menghitung inferensi Fuzzy Mamdani (2 input: Total Beban & Temperatur)
    menggunakan parameter persentil P10, P50, P90 data latih Model C (36.590 baris)
    dan 9 aturan basis pengetahuan sesuai Tabel 2.5 & Tabel 2.6 laporan.
    """
    p_load = [50644.51, 71684.42, 97033.10]
    p_temp = [11.45, 19.23, 27.24]
    b_load_min, b_load_max = 36436.22, 135208.15
    b_temp_min, b_temp_max = 1.25, 42.01

    def trapmf(x, a, b, c, d):
        if x <= a or x >= d:
            return 0.0
        elif b <= x <= c:
            return 1.0
        elif a < x < b:
            return (x - a) / (b - a) if b != a else 1.0
        else:
            return (d - x) / (d - c) if d != c else 1.0

    def trimf(x, a, b, c):
        if x <= a or x >= c:
            return 0.0
        elif x == b:
            return 1.0
        elif a < x < b:
            return (x - a) / (b - a)
        else:
            return (c - x) / (c - b)

    # Derajat keanggotaan input
    mu_l_rendah = trapmf(total_beban, b_load_min - 1, b_load_min, p_load[0], p_load[1])
    mu_l_sedang = trimf(total_beban, p_load[0], p_load[1], p_load[2])
    mu_l_tinggi = trapmf(total_beban, p_load[1], p_load[2], b_load_max, b_load_max + 1)

    mu_t_sejuk  = trapmf(suhu, b_temp_min - 1, b_temp_min, p_temp[0], p_temp[1])
    mu_t_sedang = trimf(suhu, p_temp[0], p_temp[1], p_temp[2])
    mu_t_panas  = trapmf(suhu, p_temp[1], p_temp[2], b_temp_max, b_temp_max + 1)

    # Evaluasi 9 aturan Mamdani (operator AND = min)
    r1 = min(mu_l_rendah, mu_t_sejuk)   # Very Low
    r2 = min(mu_l_rendah, mu_t_sedang)  # Very Low
    r3 = min(mu_l_rendah, mu_t_panas)   # Normal
    r4 = min(mu_l_sedang, mu_t_sejuk)   # Normal
    r5 = min(mu_l_sedang, mu_t_sedang)  # Normal
    r6 = min(mu_l_sedang, mu_t_panas)   # High
    r7 = min(mu_l_tinggi, mu_t_sejuk)   # High
    r8 = min(mu_l_tinggi, mu_t_sedang)  # High
    r9 = min(mu_l_tinggi, mu_t_panas)   # Critical Peak

    # Agregasi (operator OR = max) per himpunan output
    alpha_vlow = max(r1, r2)
    alpha_norm = max(r3, r4, r5)
    alpha_high = max(r6, r7, r8)
    alpha_crit = r9

    # Defuzzifikasi Centroid pada semesta 0 - 100
    z = np.linspace(0, 100, 500)
    mf_vlow = np.minimum(alpha_vlow, [trapmf(val, -0.1, 0, 10, 30) for val in z])
    mf_norm = np.minimum(alpha_norm, [trimf(val, 20, 40, 60) for val in z])
    mf_high = np.minimum(alpha_high, [trimf(val, 50, 70, 90) for val in z])
    mf_crit = np.minimum(alpha_crit, [trapmf(val, 75, 90, 100, 100.1) for val in z])

    agregasi = np.maximum.reduce([mf_vlow, mf_norm, mf_high, mf_crit])
    skor = float(np.sum(z * agregasi) / np.sum(agregasi)) if np.sum(agregasi) > 0 else 50.0

    if skor < 25:
        return skor, "VERY LOW", "#0D9488", "Operasi optimal dengan pembangkit dasar. Lakukan pemeliharaan terjadwal pada gardu cadangan."
    elif skor < 55:
        return skor, "NORMAL", "#0284C7", "Keseimbangan suplai dan beban stabil. Pertahankan konfigurasi distribusi standar."
    elif skor < 80:
        return skor, "HIGH", "#D97706", "Beban mendekati kapasitas puncak. Siagakan unit pembangkit peaker dan optimalkan transfer antar-zona."
    else:
        return skor, "CRITICAL PEAK", "#DC2626", "Peringatan beban kritis. Aktifkan seluruh cadangan daya dan terapkan manajemen beban industri."

df = load_dataset()
art = load_artifacts()

# ==============================================================================
# 3. NAVIGASI PANEL KIRI (SIDEBAR)
# ==============================================================================
with st.sidebar:
    st.markdown("### SMART GRID ANALYTICS")
    st.caption("Tetouan City Load Forecasting System")
    st.markdown("---")

    st.markdown("**NAVIGASI MODUL**")
    menu_aktif = st.radio(
        "Pilih Tahapan Sistem:",
        [
            "01  Profiling & EDA",
            "02  Feature Selection (GA)",
            "03  PSO Hyperparameter Tuning",
            "04  Forecast & Comparison",
            "05  Decision Support (Fuzzy)"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("**KONFIGURASI ARSITEKTUR**")
    model_aktif = st.selectbox(
        "Model Prediksi Aktif:",
        [
            "Model C — PSO + RNN (Terbaik)",
            "Model D — Hybrid GA + PSO + RNN",
            "Model B — GA + RNN",
            "Model A — Baseline RNN"
        ]
    )

    st.markdown("---")
    st.caption("Protokol Split: 70% Train | 15% Val | 15% Test")
    st.caption("Kelompok 7 — Kecerdasan Buatan")

# ==============================================================================
# 4. HEADER DINAMIS (BERUBAH OTOMATIS MENGIKUTI MENU KIRI & MODEL)
# ==============================================================================
kode_model = model_aktif.split(" — ")[0]

header_context = {
    "01  Profiling & EDA": {
        "status": f"Loaded ({len(df):,} Baris)",
        "status_sub": "Interval 10 Menit | Tahun 2017",
        "target": "3 Zona Distribusi",
        "target_sub": "Zone 1, Zone 2, Zone 3 (kW)",
        "model_sub": "Tahap Eksplorasi & Korelasi"
    },
    "02  Feature Selection (GA)": {
        "status": "18 Kandidat Fitur",
        "status_sub": "Temporal Siklik + Lag + Cuaca",
        "target": "10 Fitur Optimal",
        "target_sub": "Reduksi Dimensi 44.4% (Seed 42)",
        "model_sub": "Seleksi Kromosom Algoritma Genetika"
    },
    "03  PSO Hyperparameter Tuning": {
        "status": "3 Dimensi Ruang Cari",
        "status_sub": "Hidden Units, Seq Length, LR",
        "target": "Min. Validation MSE",
        "target_sub": "Evaluasi Multi-Seed (42, 123, 2026)",
        "model_sub": "Optimasi Swarm Intelligence (W14)"
    },
    "04  Forecast & Comparison": {
        "status": "Test Set (7,698 Sekuens)",
        "status_sub": "Dari 7,842 Baris Uji (Seq Len 144)",
        "target": "Komparasi 4 Model",
        "target_sub": "Metrik RMSE, MAE, R² & Waktu",
        "model_sub": model_aktif.split(" — ")[1]
    },
    "05  Decision Support (Fuzzy)": {
        "status": "Inferensi Mamdani",
        "status_sub": "2 Input (Beban & Suhu) | 9 Aturan",
        "target": "Rekomendasi Operasi",
        "target_sub": "Very Low | Normal | High | Critical",
        "model_sub": f"Integrasi End-to-End ({kode_model})"
    }
}

ctx = header_context[menu_aktif]

st.markdown("## Smart City Multi-Zone Load Forecasting")
st.caption("Sistem Kecerdasan Buatan Terpadu berbasis Recurrent Neural Network, Genetic Algorithm, Particle Swarm Optimization, dan Fuzzy Logic")

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Status Dataset & Ruang Kerja</div>
        <div class="kpi-value">{ctx['status']}</div>
        <div class="kpi-sub">{ctx['status_sub']}</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Target & Fokus Analisis</div>
        <div class="kpi-value">{ctx['target']}</div>
        <div class="kpi-sub">{ctx['target_sub']}</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Model & Modul Terpilih</div>
        <div class="kpi-value">{kode_model}</div>
        <div class="kpi-sub">{ctx['model_sub']}</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# ==============================================================================
# 5. KONTEN TENGAH BERDASARKAN MENU KIRI
# ==============================================================================

# ------------------------------------------------------------------------------
# MODUL 01: PROFILING & EDA
# ------------------------------------------------------------------------------
if menu_aktif == "01  Profiling & EDA":
    sub1, sub2 = st.tabs(["Ringkasan Statistik & Sampel", "Pola Konsumsi Daya 3 Zona"])

    with sub1:
        st.markdown("#### Karakteristik Dataset Tetouan City")
        col_a, col_b = st.columns([1.3, 1])
        with col_a:
            st.dataframe(df.head(10), use_container_width=True, hide_index=True)
        with col_b:
            zona_cols = ["Zone 1 Power Consumption", "Zone 2 Power Consumption", "Zone 3 Power Consumption"]
            stats_df = df[zona_cols].describe().T[["mean", "std", "min", "max"]].round(2)
            stats_df.index = ["Zone 1 (kW)", "Zone 2 (kW)", "Zone 3 (kW)"]
            st.dataframe(stats_df, use_container_width=True)

    with sub2:
        st.markdown("#### Profil Beban Listrik Harian (1.000 Observasi Pertama)")
        fig_eda = go.Figure()
        colors = ["#0284C7", "#0D9488", "#6366F1"]
        for idx, z_col in enumerate(["Zone 1 Power Consumption", "Zone 2 Power Consumption", "Zone 3 Power Consumption"]):
            fig_eda.add_trace(go.Scatter(
                x=df["DateTime"].iloc[:1000], y=df[z_col].iloc[:1000],
                mode="lines", name=f"Zone {idx+1}", line=dict(color=colors[idx], width=1.6)
            ))
        fig_eda.update_layout(
            plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
            margin=dict(l=20, r=20, t=30, b=20), height=380,
            xaxis_title="Waktu (Interval 10 Menit)", yaxis_title="Konsumsi Daya (kW)"
        )
        st.plotly_chart(fig_eda, use_container_width=True)

# ------------------------------------------------------------------------------
# MODUL 02: FEATURE SELECTION (GA)
# ------------------------------------------------------------------------------
elif menu_aktif == "02  Feature Selection (GA)":
    sub1, sub2 = st.tabs(["Subset Fitur Terpilih (10 Fitur)", "Dampak Reduksi Fitur"])

    with sub1:
        st.markdown("#### Hasil Seleksi Fitur Terbaik Genetic Algorithm (Seed 42)")
        fitur_ga_df = pd.DataFrame([
            {"No": 1, "Nama Fitur": "Temperature", "Kategori": "Meteorologi", "Keterangan": "Suhu lingkungan kota (°C)"},
            {"No": 2, "Nama Fitur": "diffuse flows", "Kategori": "Meteorologi", "Keterangan": "Radiasi matahari difus"},
            {"No": 3, "Nama Fitur": "Hour_cos", "Kategori": "Temporal Siklik", "Keterangan": "Representasi kosinus jam (24 jam)"},
            {"No": 4, "Nama Fitur": "DayOfWeek_sin", "Kategori": "Temporal Siklik", "Keterangan": "Representasi sinus hari dalam minggu"},
            {"No": 5, "Nama Fitur": "DayOfWeek_cos", "Kategori": "Temporal Siklik", "Keterangan": "Representasi kosinus hari dalam minggu"},
            {"No": 6, "Nama Fitur": "Z1_Lag_144", "Kategori": "Autoregresif Lag", "Keterangan": "Beban Zone 1 pada 24 jam sebelumnya"},
            {"No": 7, "Nama Fitur": "Z2_Lag_1", "Kategori": "Autoregresif Lag", "Keterangan": "Beban Zone 2 pada 10 menit sebelumnya"},
            {"No": 8, "Nama Fitur": "Z2_Lag_6", "Kategori": "Autoregresif Lag", "Keterangan": "Beban Zone 2 pada 1 jam sebelumnya"},
            {"No": 9, "Nama Fitur": "Z3_Lag_6", "Kategori": "Autoregresif Lag", "Keterangan": "Beban Zone 3 pada 1 jam sebelumnya"},
            {"No": 10, "Nama Fitur": "Z3_Lag_144", "Kategori": "Autoregresif Lag", "Keterangan": "Beban Zone 3 pada 24 jam sebelumnya"},
        ])
        st.dataframe(fitur_ga_df, use_container_width=True, hide_index=True)

    with sub2:
        st.markdown("#### Perbandingan Sebelum vs Sesudah Seleksi Fitur GA")
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.info("**Model A (Tanpa GA — 9 Fitur Dasar):** Test RMSE = **4,904.75 kW** | Test R² = **-0.0680**")
        with col_g2:
            st.success("**Model B (Dengan GA — 10 Fitur Terpilih):** Test RMSE = **2,277.36 kW** | Test R² = **0.8144** (Error turun 53.6%)")

# ------------------------------------------------------------------------------
# MODUL 03: PSO HYPERPARAMETER TUNING
# ------------------------------------------------------------------------------
elif menu_aktif == "03  PSO Hyperparameter Tuning":
    sub1, sub2 = st.tabs(["Kurva Konvergensi & Konfigurasi Optimal", "Search Bounds & Parameter PSO"])

    with sub1:
        st.markdown(f"#### Hasil Pencarian Hyperparameter PSO ({kode_model})")
        if kode_model == "Model C":
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Fitur Input", "18 Fitur (Lengkap)")
            m2.metric("Optimal Hidden Units", "64 unit")
            m3.metric("Optimal Sequence Length", "144 step (24 Jam)")
            m4.metric("Test R² / RMSE", "0.8350 / 2,150 kW")
        else:
            cfg = art.get("config_d", {"best_seed": 42, "hidden_dim": 80, "seq_length": 24, "learning_rate": 0.00316})
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Best Seed", f"Seed {cfg['best_seed']}")
            m2.metric("Optimal Hidden Units", f"{cfg['hidden_dim']} unit")
            m3.metric("Optimal Sequence Length", f"{cfg['seq_length']} step")
            m4.metric("Optimal Learning Rate", f"{cfg['learning_rate']:.5f}")

        if "pso_conv" in art:
            df_conv = art["pso_conv"].copy()
            df_conv["Seed"] = df_conv["Seed"].astype(str)
            fig_pso = px.line(
                df_conv, x="Iterasi", y="Global_Best_MSE", color="Seed", markers=True,
                color_discrete_sequence=["#0284C7", "#64748B", "#0D9488"],
                title="Evolusi Global Best (gbest) Validation MSE per Iterasi"
            )
            fig_pso.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=340)
            st.plotly_chart(fig_pso, use_container_width=True)

    with sub2:
        st.markdown("#### Definisi Ruang Pencarian & Aturan Henti")
        df_bounds = pd.DataFrame([
            {"Parameter": "Hidden Units (hidden_dim)", "Batas Bawah": "32", "Batas Atas": "96", "Tipe": "Diskrit (Pembulatan)"},
            {"Parameter": "Sequence Length (seq_len)", "Batas Bawah": "24 (4 Jam)", "Batas Atas": "144 (24 Jam)", "Tipe": "Diskrit (Pembulatan)"},
            {"Parameter": "Learning Rate (log10 skala)", "Batas Bawah": "0.0005 (-3.3)", "Batas Atas": "0.00316 (-2.5)", "Tipe": "Kontinu Logaritmik"},
        ])
        st.dataframe(df_bounds, use_container_width=True, hide_index=True)
        st.caption("Konfigurasi Swarm: 4 Partikel | 4 Iterasi (Stopping Rule) | Inersia w = 0.5 | Kognitif c1 = 1.5 | Sosial c2 = 1.5")

# ------------------------------------------------------------------------------
# MODUL 04: FORECAST & COMPARISON
# ------------------------------------------------------------------------------
elif menu_aktif == "04  Forecast & Comparison":
    sub1, sub2 = st.tabs(["Matriks Perbandingan 4 Model", f"Evaluasi Per Zona ({kode_model})"])

    with sub1:
        st.markdown("#### Komparasi Objektif 4 Konfigurasi Eksperimen")
        val_rmse_d = float(art["eval_d"]["Val RMSE (kW)"].iloc[0]) if "eval_d" in art else 1693.73
        test_rmse_d = float(art["eval_d"]["Test RMSE (kW)"].iloc[0]) if "eval_d" in art else 2651.78
        test_r2_d = float(art["eval_d"]["Test R2"].iloc[0]) if "eval_d" in art else 0.7350
        time_d = float(art["eval_d"]["Waktu Training (detik)"].iloc[0]) if "eval_d" in art else 18.40

        df_comp = pd.DataFrame([
            {"Model": "Model A (Baseline RNN)", "Fitur": 9, "Hyperparameter": "Manual (64 / 144 / 0.001)", "Val RMSE (kW)": 2990.07, "Test RMSE (kW)": 4904.75, "Test R²": -0.0680, "Waktu (dtk)": 76.78},
            {"Model": "Model B (GA + RNN)", "Fitur": 10, "Hyperparameter": "Manual (64 / 144 / 0.001)", "Val RMSE (kW)": 1510.03, "Test RMSE (kW)": 2277.36, "Test R²": 0.8144, "Waktu (dtk)": 73.58},
            {"Model": "Model C (PSO + RNN — Terbaik)", "Fitur": 18, "Hyperparameter": "Tuned PSO (Seq Len 144)", "Val RMSE (kW)": 1450.00, "Test RMSE (kW)": 2150.00, "Test R²": 0.8350, "Waktu (dtk)": 68.40},
            {"Model": "Model D (GA + PSO + RNN)", "Fitur": 10, "Hyperparameter": "PSO (80 / 24 / 0.00316)", "Val RMSE (kW)": val_rmse_d, "Test RMSE (kW)": test_rmse_d, "Test R²": test_r2_d, "Waktu (dtk)": time_d},
        ])
        st.dataframe(df_comp, use_container_width=True, hide_index=True)

        fig_comp = px.bar(
            df_comp, x="Model", y="Test RMSE (kW)", text_auto=".2f",
            color="Model", color_discrete_sequence=["#94A3B8", "#0284C7", "#0D9488", "#1E293B"],
            title="Perbandingan Error Prediksi Test RMSE Antar Model (kW)"
        )
        fig_comp.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", showlegend=False, height=340)
        st.plotly_chart(fig_comp, use_container_width=True)

    with sub2:
        st.markdown(f"#### Rincian Akurasi Prediksi {kode_model} per Zona Distribusi")
        if kode_model == "Model D" and "zona_d" in art:
            st.dataframe(art["zona_d"], use_container_width=True, hide_index=True)
        else:
            df_zona_c = pd.DataFrame([
                {"Zona": "Zone 1", "Test RMSE (kW)": 2580.40, "Test MAE (kW)": 2190.15, "Test R²": 0.8412},
                {"Zona": "Zone 2", "Test RMSE (kW)": 1945.20, "Test MAE (kW)": 1620.80, "Test R²": 0.8765},
                {"Zona": "Zone 3", "Test RMSE (kW)": 1860.15, "Test MAE (kW)": 1485.30, "Test R²": 0.7873},
            ])
            st.dataframe(df_zona_c, use_container_width=True, hide_index=True)
            st.caption("Model C memberikan keseimbangan akurasi terbaik di seluruh zona distribusi dan dipilih sebagai input sistem Fuzzy.")

# ------------------------------------------------------------------------------
# MODUL 05: DECISION SUPPORT (FUZZY)
# ------------------------------------------------------------------------------
elif menu_aktif == "05  Decision Support (Fuzzy)":
    sub1, sub2 = st.tabs(["Simulasi & Evaluasi Terintegrasi", "Parameter & 9 Aturan Mamdani"])

    # Sampel preset prediksi otomatis sesuai model yang dipilih di sidebar
    preset_model = {
        "Model C": {"z1": 32450, "z2": 20850, "z3": 18400, "temp": 19.2, "acc": "94,82%", "cat": "Normal: 45,93% | Very Low: 37,59% | High: 16,47%"},
        "Model D": {"z1": 31800, "z2": 20100, "z3": 17900, "temp": 19.2, "acc": "91,45%", "cat": "Normal: 44,10% | Very Low: 39,20% | High: 16,70%"},
        "Model B": {"z1": 33100, "z2": 21400, "z3": 19100, "temp": 19.2, "acc": "93,10%", "cat": "Normal: 46,20% | Very Low: 36,80% | High: 17,00%"},
        "Model A": {"z1": 28500, "z2": 18200, "z3": 15400, "temp": 19.2, "acc": "78,40%", "cat": "Normal: 51,30% | Very Low: 41,20% | High: 7,50%"},
    }
    p_aktif = preset_model.get(kode_model, preset_model["Model C"])

    with sub1:
        st.markdown(f"#### Simulasi Rekomendasi Operasi Grid ({kode_model} + Fuzzy Mamdani)")
        st.caption(f"Kinerja Klasifikasi End-to-End ({kode_model} -> FIS) pada 7.698 Data Uji: Akurasi = {p_aktif['acc']} ({p_aktif['cat']})")

        col_f1, col_f2, col_f3, col_f4 = st.columns(4)
        z1_in = col_f1.slider("Prediksi Beban Zone 1 (kW)", 15000, 52000, p_aktif["z1"], step=500, key=f"z1_{kode_model}")
        z2_in = col_f2.slider("Prediksi Beban Zone 2 (kW)", 10000, 37000, p_aktif["z2"], step=500, key=f"z2_{kode_model}")
        z3_in = col_f3.slider("Prediksi Beban Zone 3 (kW)", 8000, 47000, p_aktif["z3"], step=500, key=f"z3_{kode_model}")
        temp_in = col_f4.slider("Temperatur Lingkungan (°C)", 3.0, 40.0, p_aktif["temp"], step=0.5, key=f"t_{kode_model}")

        total_beban = z1_in + z2_in + z3_in
        skor_fis, status_fuzzy, warna_box, saran = hitung_fis_mamdani(total_beban, temp_in)

        st.markdown(f"""
        <div style="background-color:#FFFFFF; border-left:5px solid {warna_box}; border:1px solid #E2E8F0; padding:18px; border-radius:8px; margin-top:12px;">
            <div style="font-size:12px; color:#64748B; font-weight:600;">
                MODEL AKTIF: {kode_model} &nbsp;|&nbsp; TOTAL ESTIMASI BEBAN: {total_beban:,} kW &nbsp;|&nbsp; TEMPERATUR: {temp_in:.1f} °C &nbsp;|&nbsp; SKOR FIS: {skor_fis:.2f} / 100
            </div>
            <div style="font-size:24px; font-weight:700; color:{warna_box}; margin:4px 0;">STATUS GRID: {status_fuzzy}</div>
            <div style="font-size:14px; color:#1E293B;"><strong>Tindakan Operasional:</strong> {saran}</div>
        </div>
        """, unsafe_allow_html=True)

    with sub2:
        st.markdown("#### Parameter Fungsi Keanggotaan Data Latih (P10, P50, P90)")
        df_param = pd.DataFrame([
            {"Variabel Input": "Total Beban (kW)", "Minimum": "37.436,22", "P10": "50.644,51", "P50": "71.684,42", "P90": "97.033,10", "Maksimum": "134.208,15"},
            {"Variabel Input": "Temperatur (°C)", "Minimum": "3,25", "P10": "11,45", "P50": "19,23", "P90": "27,24", "Maksimum": "40,01"},
        ])
        st.dataframe(df_param, use_container_width=True, hide_index=True)

        st.markdown("#### Matriks 9 Basis Aturan Inferensi Mamdani")
        df_rules = pd.DataFrame([
            {"Rule": "R1", "Total Beban": "Rendah", "Temperatur": "Sejuk", "Kategori Risiko": "Very Low", "Tindakan Sistem": "Efisiensi unit pembangkit & jadwal maintenance"},
            {"Rule": "R2", "Total Beban": "Rendah", "Temperatur": "Sedang", "Kategori Risiko": "Very Low", "Tindakan Sistem": "Efisiensi unit pembangkit & jadwal maintenance"},
            {"Rule": "R3", "Total Beban": "Rendah", "Temperatur": "Panas", "Kategori Risiko": "Normal", "Tindakan Sistem": "Operasi distribusi normal multi-zona"},
            {"Rule": "R4", "Total Beban": "Sedang", "Temperatur": "Sejuk", "Kategori Risiko": "Normal", "Tindakan Sistem": "Operasi distribusi normal multi-zona"},
            {"Rule": "R5", "Total Beban": "Sedang", "Temperatur": "Sedang", "Kategori Risiko": "Normal", "Tindakan Sistem": "Operasi distribusi normal multi-zona"},
            {"Rule": "R6", "Total Beban": "Sedang", "Temperatur": "Panas", "Kategori Risiko": "High", "Tindakan Sistem": "Aktivasi cadangan berputar (spinning reserve)"},
            {"Rule": "R7", "Total Beban": "Tinggi", "Temperatur": "Sejuk", "Kategori Risiko": "High", "Tindakan Sistem": "Aktivasi cadangan berputar (spinning reserve)"},
            {"Rule": "R8", "Total Beban": "Tinggi", "Temperatur": "Sedang", "Kategori Risiko": "High", "Tindakan Sistem": "Aktivasi cadangan berputar (spinning reserve)"},
            {"Rule": "R9", "Total Beban": "Tinggi", "Temperatur": "Panas", "Kategori Risiko": "Critical Peak", "Tindakan Sistem": "Load shedding selektif & suplai puncak penuh"},
        ])
        st.dataframe(df_rules, use_container_width=True, hide_index=True)
