import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Pindah Kerja", page_icon="💼")

@st.cache_resource
def muat():
    return joblib.load("model.joblib")

data = muat()

ORDINAL = {
    "pendidikan": {"SD": 1, "SMA": 2, "S1": 3, "S2": 4, "S3": 5},
    "ukuran_perusahaan": {"<10": 1, "10-49": 2, "50-99": 3, "100-500": 4,
                          "500-999": 5, "1000-4999": 6, "5000-9999": 7, "10000+": 8},
    "lama_pengalaman_thn": {"<1": 0, **{str(i): i for i in range(1, 21)}, ">20": 21},
    "jeda_pindah_kerja_thn": {"Belum pernah": 0, "1": 1, "2": 2, "3": 3, "4": 4, ">4": 5},
}
KOSONG = "Tidak diketahui"

st.title("💼 Prediksi Keinginan Pindah Kerja")
st.write(f"Model: **{data['nama']}**. Isi data peserta, lalu klik Prediksi.")

with st.form("form"):
    isi = {}
    kolom = st.columns(2)
    for i, f in enumerate(data["fitur"]):
        label = f.replace("_", " ").title()
        with kolom[i % 2]:
            if f in ORDINAL:
                pilih = st.selectbox(label, list(ORDINAL[f]) + [KOSONG])
                isi[f] = ORDINAL[f].get(pilih, np.nan)
            elif f in data["cat"]:
                pilih = st.selectbox(label, data["cat"][f] + [KOSONG])
                isi[f] = np.nan if pilih == KOSONG else pilih
            else:
                mn, med, mx = data["num"][f]
                isi[f] = st.number_input(label, min_value=mn, max_value=mx, value=med)
    kirim = st.form_submit_button("Prediksi")

if kirim:
    X = pd.DataFrame([isi])[data["fitur"]]
    for c in data["cat"]:
        X[c] = X[c].astype(object)
    pred = model_pred = data["model"].predict(X)[0]
    peluang = data["model"].predict_proba(X)[0, 1]
    if model_pred == 1:
        st.warning("Peserta diprediksi INGIN pindah kerja.")
    else:
        st.success("Peserta diprediksi TIDAK ingin pindah kerja.")
    st.metric("Peluang ingin pindah", f"{peluang:.1%}")
    st.progress(float(peluang))

st.subheader("Fitur paling berpengaruh")
st.bar_chart(data["penting"], horizontal=True)