import os
import glob
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ==============================================================================
# KONFIGURASI HALAMAN STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="Dashboard Peramalan Konsumsi Daya Tetouan (W14)",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# FUNGSI PEMUAT DATA OTOMATIS
# ==============================================================================
@st.cache_data
def cari_folder_hasil():
    kandidat_folder = [
        "W14_Hasil",
        "./W14_Hasil",
        "/content/drive/MyDrive/W14_Hasil",
        os.path.expanduser("~/W14_Hasil"),
    ]
    for f in kandidat_folder:
        if os.path.isdir(f):
            return f
    pencarian = glob.glob("**/forecast_model_*_all_seeds.csv", recursive=True)
    if pencarian:
        return os.path.dirname(pencarian[0]) or "."
    return "."

@st.cache_data
def muat_csv_aman(path_file):
    if os.path.exists(path_file):
        df = pd.read_csv(path_file)
        if "DateTime" in df.columns:
            df["DateTime"] = pd.to_datetime(df["DateTime"])
        return df
    return None

FOLDER_DATA = cari_folder_hasil()

# ==============================================================================
# SIDEBAR NAVIGASI
# ==============================================================================
st.sidebar.title("⚡ Navigasi Analisis W14")
st.sidebar.markdown("**Studi Kasus:** Konsumsi Daya Listrik Kota Tetouan (Multi-Zona)")

menu = st.sidebar.radio(
    "Pilih Menu Evaluasi:",
    [
        "01 | Ringkasan Metodologi & Arsitektur",
        "02 | Eksplorasi Dataset & Pola Beban",
        "03 | Evaluasi Model A & B (Baseline & GA-RNN)",
        "04 | Evaluasi Model D (GA + PSO + RNN)",
        "05 | Komparasi Lintas Model & Multi-Seed",
        "06 | Analisis Residual & Error Per Zona"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(f"📂 **Direktori Data Aktif:**\n`{FOLDER_DATA}`")

# ==============================================================================
# MENU 01: RINGKASAN METODOLOGI & ARSITEKTUR
# ==============================================================================
if menu.startswith("01"):
    st.title("⚡ Peramalan Konsumsi Daya Listrik Multi-Zona Kota Tetouan")
    st.subheader("Optimasi Seleksi Fitur (GA) dan Hiperparameter (PSO) pada Elman RNN")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Observasi Bersih", "52.272 baris", "Interval 10 Menit")
    col2.metric("Target Peramalan", "3 Zona Daya", "Z1, Z2, Z3 (kW)")
    col3.metric("Skema Validasi", "70% / 15% / 15%", "Train / Val / Test")
    col4.metric("Uji Stabilitas", "3 Random Seed", "42, 123, 2026")

    st.markdown("---")
    st.markdown("### Hierarki Skenario Eksperimen")
    df_skenario = pd.DataFrame([
        {
            "Kode Model": "Model A",
            "Nama Pendekatan": "Baseline Elman RNN",
            "Metode Seleksi Fitur": "Seluruh Fitur (18 Fitur)",
            "Metode Tuning Hiperparameter": "Default / Manual (Seq=36, Hidden=32, LR=0.001)"
        },
        {
            "Kode Model": "Model B",
            "Nama Pendekatan": "GA + Elman RNN",
            "Metode Seleksi Fitur": "Genetic Algorithm (10 Fitur Terpilih)",
            "Metode Tuning Hiperparameter": "Default / Manual (Seq=36, Hidden=32, LR=0.001)"
        },
        {
            "Kode Model": "Model C",
            "Nama Pendekatan": "PSO + Elman RNN",
            "Metode Seleksi Fitur": "Seluruh Fitur (18 Fitur)",
            "Metode Tuning Hiperparameter": "Particle Swarm Optimization (PSO)"
        },
        {
            "Kode Model": "Model D",
            "Nama Pendekatan": "GA + PSO + Elman RNN (Hibrida)",
            "Metode Seleksi Fitur": "Genetic Algorithm (10 Fitur Terpilih)",
            "Metode Tuning Hiperparameter": "PSO (Seq=144, Hidden=64, LR=0.001361)"
        }
    ])
    st.table(df_skenario)

    st.markdown("### 10 Fitur Terpilih Hasil Seleksi Genetic Algorithm (Model B & Model D)")
    st.success(
        "`Temperature`, `diffuse flows`, `Hour_cos`, `DayOfWeek_sin`, `DayOfWeek_cos`, "
        "`Z1_Lag_144`, `Z2_Lag_1`, `Z2_Lag_6`, `Z3_Lag_6`, `Z3_Lag_144`"
    )

# ==============================================================================
# MENU 02: EKSPLORASI DATASET & POLA BEBAN
# ==============================================================================
elif menu.startswith("02"):
    st.title("📊 Eksplorasi Data & Dinamika Beban Listrik")

    kandidat_raw = glob.glob("**/Tetuan City power consumption.csv", recursive=True)
    if kandidat_raw:
        df_raw = pd.read_csv(kandidat_raw[0])
        df_raw.columns = df_raw.columns.str.replace(r"\s+", " ", regex=True).str.strip()
        df_raw["DateTime"] = pd.to_datetime(df_raw["DateTime"])

        st.markdown("#### Statistik Deskriptif Variabel Utama")
        st.dataframe(df_raw.describe().T[["count", "mean", "std", "min", "50%", "max"]], use_container_width=True)

        jumlah_titik = st.slider("Jumlah titik observasi pertama yang ditampilkan:", 144, 2016, 432, step=144)
        df_sub = df_raw.iloc[:jumlah_titik]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_sub["DateTime"], y=df_sub["Zone 1 Power Consumption"], name="Zona 1 (kW)"))
        fig.add_trace(go.Scatter(x=df_sub["DateTime"], y=df_sub["Zone 2 Power Consumption"], name="Zona 2 (kW)"))
        fig.add_trace(go.Scatter(x=df_sub["DateTime"], y=df_sub["Zone 3 Power Consumption"], name="Zona 3 (kW)"))
        fig.update_layout(
            title="Profil Konsumsi Daya Listrik Tiga Zona (Interval 10 Menit)",
            xaxis_title="Waktu",
            yaxis_title="Daya (kW)",
            hovermode="x unified",
            height=450
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("File mentah `Tetuan City power consumption.csv` tidak ditemukan di direktori lokal aplikasi. Letakkan satu folder dengan `app.py` untuk mengaktifkan eksplorasi data mentah.")

# ==============================================================================
# MENU 03: EVALUASI MODEL A & B
# ==============================================================================
elif menu.startswith("03"):
    st.title("📈 Evaluasi Model A (Baseline RNN) & Model B (GA + RNN)")

    df_eval_a = muat_csv_aman(os.path.join(FOLDER_DATA, "eval_model_A_all_seeds.csv"))
    df_eval_b = muat_csv_aman(os.path.join(FOLDER_DATA, "eval_model_B_all_seeds.csv"))

    if df_eval_a is not None or df_eval_b is not None:
        gabung_ab = pd.concat([d for d in [df_eval_a, df_eval_b] if d is not None], ignore_index=True)
        st.markdown("#### Tabel Evaluasi Multi-Seed (Model A & Model B)")
        st.dataframe(gabung_ab, use_container_width=True)

        fig_ab = px.bar(
            gabung_ab,
            x="Seed",
            y="Test_RMSE_kW",
            color="Model",
            barmode="group",
            text_auto=".2f",
            title="Perbandingan Test RMSE (kW) Model A vs Model B per Random Seed"
        )
        st.plotly_chart(fig_ab, use_container_width=True)
    else:
        st.warning("File `eval_model_A_all_seeds.csv` atau `eval_model_B_all_seeds.csv` belum ditemukan di folder hasil.")

# ==============================================================================
# MENU 04: EVALUASI MODEL D (GA + PSO + RNN)
# ==============================================================================
elif menu.startswith("04"):
    st.title("🚀 Evaluasi Model D: Hibrida GA + PSO + Elman RNN")
    st.caption(
        "Konfigurasi Optimal Model D: **10 Fitur Terpilih GA** | **Sequence Length = 144** | "
        "**Hidden Units = 64** | **Learning Rate = 0.001361**"
    )

    path_fc_d   = os.path.join(FOLDER_DATA, "forecast_model_D_all_seeds.csv")
    path_eval_d = os.path.join(FOLDER_DATA, "eval_model_D_all_seeds.csv")

    df_fc_d   = muat_csv_aman(path_fc_d)
    df_eval_d = muat_csv_aman(path_eval_d)

    if df_fc_d is None or df_eval_d is None:
        st.error(
            "File hasil Model D (`forecast_model_D_all_seeds.csv` dan `eval_model_D_all_seeds.csv`) "
            "tidak ditemukan. Jalankan cell Model D di Colab terlebih dahulu dan simpan CSV-nya ke folder `W14_Hasil`."
        )
    else:
        st.markdown("#### 1. Metrik Kinerja Model D Across Random Seeds (42, 123, 2026)")
        st.dataframe(df_eval_d, use_container_width=True)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rata-rata Test RMSE", f"{df_eval_d['Test_RMSE_kW'].mean():.2f} kW", f"± {df_eval_d['Test_RMSE_kW'].std():.2f} kW")
        c2.metric("Rata-rata Test MAE", f"{df_eval_d['Test_MAE_kW'].mean():.2f} kW", f"± {df_eval_d['Test_MAE_kW'].std():.2f} kW")
        c3.metric("Rata-rata R² Score", f"{df_eval_d['Test_R2'].mean():.4f}")
        seed_terbaik = df_eval_d.loc[df_eval_d["Test_RMSE_kW"].idxmin()]
        c4.metric("Seed Terbaik", f"Seed {int(seed_terbaik['Seed'])}", f"RMSE: {seed_terbaik['Test_RMSE_kW']:.2f} kW")

        st.markdown("---")
        st.markdown("#### 2. Visualisasi Aktual vs Prediksi Model D")

        col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
        pilih_seed = col_ctrl1.selectbox("Pilih Random Seed:", sorted(df_fc_d["Seed"].unique()))
        pilih_zona = col_ctrl2.selectbox("Pilih Zona Konsumsi:", ["Zona 1", "Zona 2", "Zona 3"])
        rentang_step = col_ctrl3.slider("Rentang Horizon Tampilan (Langkah 10 Menit):", 72, 1008, 288, step=72)

        map_kolom = {
            "Zona 1": ("Actual_Z1_kW", "Pred_Z1_kW"),
            "Zona 2": ("Actual_Z2_kW", "Pred_Z2_kW"),
            "Zona 3": ("Actual_Z3_kW", "Pred_Z3_kW"),
        }
        kol_akt, kol_pred = map_kolom[pilih_zona]

        df_plot = df_fc_d[df_fc_d["Seed"] == pilih_seed].iloc[:rentang_step]
        sumbu_x = df_plot["DateTime"] if "DateTime" in df_plot.columns else df_plot["Step"]

        fig_d = go.Figure()
        fig_d.add_trace(go.Scatter(
            x=sumbu_x, y=df_plot[kol_akt],
            mode="lines", name="Aktual (kW)",
            line=dict(color="#1f77b4", width=2)
        ))
        fig_d.add_trace(go.Scatter(
            x=sumbu_x, y=df_plot[kol_pred],
            mode="lines", name="Prediksi Model D (kW)",
            line=dict(color="#ff7f0e", width=2, dash="dash")
        ))
        fig_d.update_layout(
            title=f"Perbandingan Aktual vs Prediksi Model D — {pilih_zona} (Seed {pilih_seed})",
            xaxis_title="Waktu / Langkah Observasi",
            yaxis_title="Konsumsi Daya (kW)",
            hovermode="x unified",
            height=460
        )
        st.plotly_chart(fig_d, use_container_width=True)

# ==============================================================================
# MENU 05: KOMPARASI LINTAS MODEL & MULTI-SEED
# ==============================================================================
elif menu.startswith("05"):
    st.title("🏆 Komparasi Kinerja Lintas Model (A, B, C, dan D)")

    daftar_file_eval = sorted(glob.glob(os.path.join(FOLDER_DATA, "eval_model_*_all_seeds.csv")))
    if not daftar_file_eval:
        st.warning("Belum ditemukan file `eval_model_*_all_seeds.csv` di direktori hasil.")
    else:
        df_semua_eval = pd.concat([pd.read_csv(f) for f in daftar_file_eval], ignore_index=True)

        st.markdown("#### Rekapitulasi Seluruh Pengujian Multi-Seed")
        st.dataframe(df_semua_eval, use_container_width=True)

        ringkasan_model = (
            df_semua_eval.groupby("Model", as_index=False)
            .agg(
                Mean_RMSE_kW=("Test_RMSE_kW", "mean"),
                Std_RMSE_kW=("Test_RMSE_kW", "std"),
                Mean_MAE_kW=("Test_MAE_kW", "mean"),
                Mean_R2=("Test_R2", "mean"),
                Mean_RMSE_Z1=("RMSE_Z1_kW", "mean"),
                Mean_RMSE_Z2=("RMSE_Z2_kW", "mean"),
                Mean_RMSE_Z3=("RMSE_Z3_kW", "mean"),
            )
            .sort_values("Mean_RMSE_kW")
        )

        st.markdown("#### Peringkat Rata-Rata Performa Antar Model (Mean ± Std)")
        st.dataframe(ringkasan_model.round(4), use_container_width=True)

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            fig_cmp_rmse = px.bar(
                ringkasan_model,
                x="Model",
                y="Mean_RMSE_kW",
                error_y="Std_RMSE_kW",
                color="Model",
                text_auto=".2f",
                title="Rata-rata Test RMSE (kW) Antar Model (Lebih Rendah Lebih Baik)"
            )
            st.plotly_chart(fig_cmp_rmse, use_container_width=True)

        with col_g2:
            df_melt_zona = ringkasan_model.melt(
                id_vars="Model",
                value_vars=["Mean_RMSE_Z1", "Mean_RMSE_Z2", "Mean_RMSE_Z3"],
                var_name="Zona",
                value_name="RMSE_kW"
            )
            fig_cmp_zona = px.bar(
                df_melt_zona,
                x="Zona",
                y="RMSE_kW",
                color="Model",
                barmode="group",
                text_auto=".1f",
                title="Perbandingan Rata-rata RMSE per Zona Konsumsi"
            )
            st.plotly_chart(fig_cmp_zona, use_container_width=True)

# ==============================================================================
# MENU 06: ANALISIS RESIDUAL & ERROR PER ZONA
# ==============================================================================
elif menu.startswith("06"):
    st.title("🔍 Analisis Residual & Distribusi Galat Prediksi (Model D)")

    path_fc_d = os.path.join(FOLDER_DATA, "forecast_model_D_all_seeds.csv")
    df_fc_d = muat_csv_aman(path_fc_d)

    if df_fc_d is None:
        st.warning("File `forecast_model_D_all_seeds.csv` tidak ditemukan.")
    else:
        seed_res = st.selectbox("Pilih Seed untuk Analisis Residual:", sorted(df_fc_d["Seed"].unique()))
        df_r = df_fc_d[df_fc_d["Seed"] == seed_res].copy()

        df_r["Err_Z1"] = df_r["Actual_Z1_kW"] - df_r["Pred_Z1_kW"]
        df_r["Err_Z2"] = df_r["Actual_Z2_kW"] - df_r["Pred_Z2_kW"]
        df_r["Err_Z3"] = df_r["Actual_Z3_kW"] - df_r["Pred_Z3_kW"]

        df_err_long = pd.DataFrame({
            "Zona": (["Zona 1"] * len(df_r)) + (["Zona 2"] * len(df_r)) + (["Zona 3"] * len(df_r)),
            "Residual_kW": np.concatenate([df_r["Err_Z1"].values, df_r["Err_Z2"].values, df_r["Err_Z3"].values])
        })

        fig_hist = px.histogram(
            df_err_long,
            x="Residual_kW",
            color="Zona",
            barmode="overlay",
            nbins=60,
            opacity=0.65,
            title=f"Distribusi Residual Prediksi Model D (Aktual - Prediksi) — Seed {seed_res}"
        )
        fig_hist.add_vline(x=0, line_dash="dash", line_color="black")
        st.plotly_chart(fig_hist, use_container_width=True)
