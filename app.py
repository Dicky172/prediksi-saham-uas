import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from scipy.io import arff

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Prediksi Saham AI - UAS",
    page_icon="📈",
    layout="wide"
)

# ==========================================
# 1. FUNGSI LOAD MODEL & SCALER
# ==========================================
@st.cache_resource
def load_resources():
    try:
        # Sesuaikan nama file dengan model terbaikmu (MLP/XGBoost/RF)
        model = joblib.load('stock_model_mlp.pkl') 
        scaler = joblib.load('scaler_mlp.pkl')
        return model, scaler
    except FileNotFoundError:
        st.error("ERROR: File model (.pkl) atau scaler tidak ditemukan!")
        st.stop()

model, scaler = load_resources()

# ==========================================
# 2. FEATURE ENGINEERING (HARUS SAMA DENGAN TRAINING)
# ==========================================
def extract_features(df_input):
    # Copy dataframe biar aman
    features = df_input.copy()
    
    # Hapus kolom class jika ada (untuk data test)
    if 'class' in features.columns:
        features = features.drop('class', axis=1)
    
    # Buat DataFrame baru untuk menampung fitur
    df_new = features.copy()
    
    # --- LOGIKA FITUR SAMA PERSIS DENGAN SAAT TRAINING ---
    df_new['mean'] = features.mean(axis=1)
    df_new['std'] = features.std(axis=1)
    df_new['min'] = features.min(axis=1)
    df_new['max'] = features.max(axis=1)
    
    # Momentum (t-1 dikurangi t-5)
    # iloc[:, -1] adalah t-1, iloc[:, -5] adalah t-5
    df_new['short_momentum'] = features.iloc[:, -1] - features.iloc[:, -5]
    
    # Volatilitas 5 hari terakhir
    df_new['short_volatility'] = features.iloc[:, -5:].std(axis=1)
    
    return df_new

# ==========================================
# 3. TAMPILAN UTAMA (UI)
# ==========================================
st.title("📈 Sistem Prediksi Kenaikan Saham (Deep Learning)")
st.markdown("""
Aplikasi ini menggunakan **Neural Network (MLP)** untuk memprediksi apakah harga saham akan 
**naik signifikan (>5%)** setelah rilis laporan keuangan.
""")

# Sidebar
st.sidebar.header("Panel Kontrol")
option = st.sidebar.radio("Pilih Sumber Data:", ["Gunakan Data Test (Demo)", "Upload File CSV"])

input_data = None
raw_data_plot = None # Untuk plotting grafik

if option == "Gunakan Data Test (Demo)":
    # Load data ARFF untuk demo
    try:
        data, meta = arff.loadarff('SharePriceIncrease_TEST.arff')
        df_test = pd.DataFrame(data)
        df_test['class'] = df_test['class'].str.decode('utf-8').astype(int)
        
        # Pilih index sampel
        idx = st.sidebar.number_input("Pilih Nomor Sampel (Index)", min_value=0, max_value=len(df_test)-1, value=0)
        
        # Ambil data raw (60 hari)
        raw_row = df_test.iloc[[idx]].drop('class', axis=1)
        actual_class = df_test.iloc[idx]['class']
        
        input_data = raw_row
        raw_data_plot = raw_row.values.flatten()
        
        st.info(f"Label Asli Data Ini: **{'Naik >5% (Kelas 1)' if actual_class == 1 else 'Tidak Naik (Kelas 0)'}**")
        
    except Exception as e:
        st.error(f"Gagal memuat file ARFF: {e}")

elif option == "Upload File CSV":
    uploaded_file = st.sidebar.file_uploader("Upload CSV (60 kolom, tanpa header)", type=["csv"])
    if uploaded_file is not None:
        try:
            input_data = pd.read_csv(uploaded_file, header=None)
            # Ambil baris pertama saja jika user upload banyak
            if len(input_data) > 1:
                st.warning("File berisi banyak baris. Hanya baris pertama yang akan diproses.")
                input_data = input_data.iloc[[0]]
            
            raw_data_plot = input_data.values.flatten()
        except Exception as e:
            st.error(f"Error membaca CSV: {e}")

# ==========================================
# 4. PROSES PREDIKSI
# ==========================================
if input_data is not None:
    # Tampilkan Grafik Pergerakan Harga
    st.subheader("Grafik Pergerakan Harga (60 Hari Terakhir)")
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(raw_data_plot, color='blue', linewidth=2)
    ax.set_title("Trend Harga Sebelum Pengumuman")
    ax.set_xlabel("Hari (t-60 sampai t-1)")
    ax.set_ylabel("Perubahan Harga (%)")
    ax.axhline(0, color='black', linestyle='--', linewidth=0.8) # Garis nol
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

    # Tombol Prediksi
    if st.button("🔍 PREDIKSI SEKARANG", type="primary"):
        with st.spinner('Sedang menganalisis pola...'):
            try:
                # 1. Feature Engineering
                data_engineered = extract_features(input_data)
                
                # 2. Imputasi (Jaga-jaga kalau ada NaN)
                data_engineered = data_engineered.interpolate(method='linear', limit_direction='both', axis=1)
                data_engineered = data_engineered.fillna(0) # Final check

                # 3. Scaling (Wajib pakai scaler yang sama dengan training)
                data_scaled = scaler.transform(data_engineered)
                
                # 4. Prediksi
                # Kita pakai threshold 0.4 (atau sesuaikan dengan hasil tuningmu)
                THRESHOLD = 0.4 
                probabilitas = model.predict_proba(data_scaled)[0, 1] # Ambil probabilitas kelas 1
                
                prediction = 1 if probabilitas >= THRESHOLD else 0
                
                # 5. Tampilkan Hasil
                st.divider()
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Probabilitas Kenaikan", f"{probabilitas*100:.2f}%")
                
                with col2:
                    if prediction == 1:
                        st.success("## 🚀 KEPUTUSAN: BELI")
                        st.write("Model memprediksi harga akan **NAIK >5%**.")
                    else:
                        st.error("## 🛑 KEPUTUSAN: TAHAN / JUAL")
                        st.write("Model memprediksi harga **TIDAK AKAN NAIK SIGNIFIKAN**.")
                        
            except Exception as e:
                st.error(f"Terjadi kesalahan saat prediksi: {e}")