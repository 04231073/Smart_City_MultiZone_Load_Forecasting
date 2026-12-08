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
