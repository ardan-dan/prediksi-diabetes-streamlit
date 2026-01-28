import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime

# 1. Konfigurasi Halaman
st.set_page_config(page_title="Medical Decision Support System", page_icon="🩺", layout="wide")

# 2. Custom CSS
st.markdown("""
    <style>
    [data-testid="stSidebar"] { background-color: rgba(255, 255, 255, 0.8); }
    .medical-card {
        padding: 25px; border-radius: 15px;
        background-color: rgba(255, 255, 255, 0.9);
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.2);
        margin-bottom: 25px; border: 1px solid rgba(255, 255, 255, 0.18);
    }
    .result-box {
        padding: 20px; border-radius: 10px; margin-top: 10px;
        color: white; font-weight: bold; text-align: center; font-size: 24px;
    }
    </style>
    """, unsafe_allow_html=True)

# 3. Load Assets
@st.cache_resource
def load_assets():
    with open('svm_model.pkl', 'rb') as f: model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f: scaler = pickle.load(f)
    return model, scaler

model, scaler = load_assets()
DB_FILE = "history_pasien.csv"

def save_to_db(data_dict):
    df_new = pd.DataFrame([data_dict])
    if not os.path.isfile(DB_FILE): df_new.to_csv(DB_FILE, index=False)
    else: df_new.to_csv(DB_FILE, mode='a', header=False, index=False)

# 4. Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/387/387561.png", width=120)
    st.title("Sistem Pakar Medis")
    st.markdown("---")
    menu = st.radio("Navigasi Utama", ["Analisis Diagnosa", "Arsip Pasien"])
    st.caption("Fokus: Penanganan & Antisipasi")

# 5. Preprocessing
def preprocess(df):
    smoking_map = {'never': 'never', 'current': 'current', 'former': 'past_smoker', 
                   'not current': 'past_smoker', 'ever': 'past_smoker', 'No Info': 'unknown'}
    df['smoking_history'] = df['smoking_history'].map(smoking_map)
    processed = pd.DataFrame({
        'age': df['age'], 'hypertension': df['hypertension'], 'heart_disease': df['heart_disease'],
        'bmi': df['bmi'], 'HbA1c_level': df['HbA1c_level'], 'blood_glucose_level': df['blood_glucose_level'],
        'gender_Male': (df['gender'] == 'Male').astype(int),
        'smoking_history_never': (df['smoking_history'] == 'never').astype(int),
        'smoking_history_past_smoker': (df['smoking_history'] == 'past_smoker').astype(int),
        'smoking_history_unknown': (df['smoking_history'] == 'unknown').astype(int)
    })
    return scaler.transform(processed)

# --- HALAMAN 1: ANALISIS DIAGNOSA ---
if menu == "Analisis Diagnosa":
    st.markdown("## 🩺 Analisis Diagnosa & Solusi Pasien")
    st.markdown('<div class="medical-card">', unsafe_allow_html=True)
    nama_pasien = st.text_input("👤 Nama Lengkap Pasien", placeholder="Input nama pasien...")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        gender = st.selectbox("Jenis Kelamin", ["Female", "Male"])
        age = st.number_input("Usia", 0, 100, 45)
        hypertension = st.selectbox("Hipertensi", [0, 1], format_func=lambda x: "Ya" if x==1 else "Tidak")
    with col2:
        bmi = st.number_input("BMI (Indeks Massa Tubuh)", value=25.0)
        hba1c = st.number_input("Level HbA1c (%)", value=5.5)
        heart_disease = st.selectbox("Penyakit Jantung", [0, 1], format_func=lambda x: "Ya" if x==1 else "Tidak")
    with col3:
        glucose = st.number_input("Gula Darah (mg/dL)", value=120)
        smoking = st.selectbox("Riwayat Merokok", ["never", "current", "former", "ever", "No Info"])
    
    if st.button("🚀 JALANKAN ANALISIS MEDIS"):
        if not nama_pasien:
            st.error("Silakan isi Nama Pasien.")
        else:
            input_raw = pd.DataFrame([{
                'gender': gender, 'age': age, 'hypertension': hypertension,
                'heart_disease': heart_disease, 'smoking_history': smoking,
                'bmi': bmi, 'HbA1c_level': hba1c, 'blood_glucose_level': glucose
            }])
            
            scaled_input = preprocess(input_raw)
            prediction = model.predict(scaled_input)[0]
            
            # --- LOGIKA ANALISIS GEJALA ---
            gejala_tinggi = []
            if glucose > 140: gejala_tinggi.append(f"Gula Darah Tinggi ({glucose} mg/dL)")
            if hba1c > 6.5: gejala_tinggi.append(f"HbA1c Tinggi ({hba1c}%)")
            if bmi > 27: gejala_tinggi.append(f"BMI Berlebih ({bmi})")
            if hypertension == 1: gejala_tinggi.append("Riwayat Hipertensi Aktif")

            # --- LOGIKA OUTPUT & SOLUSI ---
            if prediction == 1:
                status = "TERDETEKSI DIABETES"
                warna = "#e74c3c" # Merah
                rekomendasi = "Pasien memerlukan pemeriksaan klinis mendalam."
                penanganan = ["Segera konsultasi ke Dokter Spesialis Penyakit Dalam.", "Lakukan tes toleransi glukosa oral.", "Mulai diet rendah indeks glikemik."]
                antisipasi = ["Monitor kadar gula darah harian.", "Kurangi konsumsi karbohidrat olahan.", "Tingkatkan aktivitas fisik rutin (min. 30 menit)."]
            else:
                status = "TIDAK DIABETES (SEHAT)"
                warna = "#27ae60" # Hijau
                rekomendasi = "Kondisi pasien stabil, pertahankan gaya hidup."
                penanganan = ["Tidak diperlukan pengobatan medis intensif.", "Cukup lakukan check-up rutin setiap 6 bulan."]
                antisipasi = ["Pertahankan pola makan seimbang.", "Hindari kebiasaan merokok dan gaya hidup sedenter.", "Jaga berat badan ideal."]

            # Simpan Data
            data_to_save = input_raw.iloc[0].to_dict()
            data_to_save['nama'] = nama_pasien.upper(); data_to_save['tanggal'] = datetime.now().strftime("%Y-%m-%d %H:%M")
            data_to_save['hasil'] = status
            save_to_db(data_to_save)
            
            # --- TAMPILAN OUTPUT ---
            st.markdown(f'<div class="result-box" style="background-color: {warna};">{status}</div>', unsafe_allow_html=True)
            
            st.markdown("### 🔍 Analisis Indikator Klinis")
            if gejala_tinggi:
                st.warning(f"**Indikator yang Perlu Diwaspadai:** {', '.join(gejala_tinggi)}")
            else:
                st.info("Seluruh indikator klinis berada dalam ambang batas normal.")

            tab1, tab2 = st.tabs(["💊 Penanganan (Handling)", "🛡️ Antisipasi (Prevention)"])
            with tab1:
                st.write(f"**Rekomendasi Utama:** {rekomendasi}")
                for p in penanganan: st.write(f"- {p}")
            with tab2:
                for a in antisipasi: st.write(f"- {a}")

    st.markdown('</div>', unsafe_allow_html=True)

# --- HALAMAN 2: ARSIP PASIEN (DENGAN FITUR HAPUS) ---
else:
    st.markdown("## 🗂️ Arsip Riwayat Medis")
    if os.path.isfile(DB_FILE):
        df_history = pd.read_csv(DB_FILE)
        
        st.markdown('<div class="medical-card">', unsafe_allow_html=True)
        # Layout kolom untuk selectbox dan tombol hapus
        col_select, col_del = st.columns([3, 1])
        
        with col_select:
            selected_name = st.selectbox("Cari Pasien", options=df_history['nama'].unique())
        
        with col_del:
            st.write("") # Spacer agar sejajar dengan selectbox
            if st.button("🗑️ Hapus Riwayat Pasien"):
                # Menghapus data pasien yang dipilih
                df_history = df_history[df_history['nama'] != selected_name]
                df_history.to_csv(DB_FILE, index=False)
                st.toast(f"Data {selected_name} berhasil dihapus!")
                st.rerun()

        if selected_name:
            data = df_history[df_history['nama'] == selected_name].sort_values(by='tanggal', ascending=False)
            st.write(f"Menampilkan riwayat untuk: **{selected_name}**")
            st.table(data[['tanggal', 'hasil', 'blood_glucose_level', 'HbA1c_level', 'bmi']])
        st.markdown('</div>', unsafe_allow_html=True)

        # Fitur Hapus Seluruh Database
        with st.expander("⚠️ Pengaturan Lanjut"):
            if st.button("🔥 Hapus Seluruh Database Riwayat"):
                if os.path.exists(DB_FILE):
                    os.remove(DB_FILE)
                    st.success("Seluruh riwayat telah berhasil dibersihkan.")
                    st.rerun()
    else:

        st.info("Belum ada arsip riwayat medis.")
