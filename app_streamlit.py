import streamlit as st
import pandas as pd
import joblib

model = joblib.load('model_coding_rf.joblib')

st.set_page_config(page_title="Prediksi Level Coding", page_icon="💻")

st.title("💻 Aplikasi Prediksi Level Coding Siswa")
st.write("Masukkan data siswa di bawah ini untuk memprediksi level kemampuan coding mereka.")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        hours = st.number_input("Jam Coding Harian", min_value=0.0, max_value=24.0, value=2.0, step=0.5)
        typing = st.number_input("Kecepatan Mengetik (WPM)", min_value=0, max_value=200, value=40)
        lang = st.selectbox("Bahasa Pemrograman Utama", ["Python", "Java", "C++"])
        
    with col2:
        impor = st.selectbox("Paham Import Library?", ["Yes", "No"])
        oop = st.selectbox("Paham Konsep OOP?", ["Yes", "No"])
        
    submit_btn = st.form_submit_button("Prediksi Level")

if submit_btn:
    data_input = pd.DataFrame(
        [[hours, typing, lang, impor, oop]], 
        columns=["hours_coding_daily", "typing_speed", "preferred_language", "import_usage", "oop_usage"]
    )
    
    prediksi = model.predict(data_input)[0]
    proba = max(model.predict_proba(data_input)[0]) * 100
    
    st.markdown("---")
    st.subheader("Hasil Prediksi:")
    
    if prediksi == "Advanced":
        st.success(f"Level: **{prediksi}**")
    elif prediksi == "Intermediate":
        st.info(f"Level: **{prediksi}**")
    else:
        st.warning(f"Level: **{prediksi}**")
        
st.write(f"Tingkat Keyakinan Model: **{proba:.2f}%**")
st.ballons()
st.subheader("Visualisasi Data")

st.pyplot(fig) 
st.caption("Dibuat Oleh **Denita**")