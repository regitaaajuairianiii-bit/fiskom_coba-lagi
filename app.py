
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# =============================
# KONFIGURASI HALAMAN
# =============================
st.set_page_config(page_title="Dashboard Analisis Nilai", layout="wide")
st.title("📊 Dashboard Analisis Nilai Siswa")

# =============================
# UPLOAD FILE
# =============================
uploaded_file = st.sidebar.file_uploader("Upload file Excel", type=["xlsx"])

if uploaded_file is None:
    st.warning("Silakan upload file Excel terlebih dahulu")
    st.stop()

df = pd.read_excel(uploaded_file)
data = df.select_dtypes(include=np.number)

# =============================
# KPI
# =============================
rata_rata = data.mean().mean()
nilai_tertinggi = data.max().max()
nilai_terendah = data.min().min()

col1, col2, col3 = st.columns(3)

col1.metric("Rata-rata Nilai", round(rata_rata,2))
col2.metric("Nilai Tertinggi", nilai_tertinggi)
col3.metric("Nilai Terendah", nilai_terendah)

st.divider()

# =============================
# HISTOGRAM
# =============================
st.subheader("Distribusi Nilai per Soal")

soal_pilih = st.selectbox("Pilih Soal", data.columns)

fig_hist = px.histogram(
    data,
    x=soal_pilih,
    nbins=10,
    title=f"Distribusi Nilai {soal_pilih}"
)

st.plotly_chart(fig_hist, use_container_width=True)

# =============================
# RATA-RATA PER SOAL
# =============================
mean_per_soal = data.mean().sort_values()

fig_bar = px.bar(
    x=mean_per_soal.index,
    y=mean_per_soal.values,
    title="Rata-rata Nilai per Soal"
)

st.plotly_chart(fig_bar, use_container_width=True)

# =============================
# HEATMAP KORELASI
# =============================
st.subheader("Heatmap Korelasi")

corr = data.corr()

fig_corr = px.imshow(
    corr,
    text_auto=True,
    zmin=-1,
    zmax=1,
    title="Korelasi Antar Soal"
)

st.plotly_chart(fig_corr, use_container_width=True)

# =============================
# CLUSTERING
# =============================
st.subheader("Segmentasi Siswa")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster = kmeans.fit_predict(X_scaled)

df["Cluster"] = cluster

fig_cluster = px.scatter(
    df,
    x=data.columns[0],
    y=data.columns[1],
    color="Cluster",
    title="Segmentasi Siswa"
)

st.plotly_chart(fig_cluster, use_container_width=True)

# =============================
# REGRESI
# =============================
st.subheader("Analisis Regresi")

X = sm.add_constant(data.iloc[:, :-1])
y = data.iloc[:, -1]

model = sm.OLS(y, X).fit()
coef = model.params[1:]

fig_reg = px.bar(
    x=coef.index,
    y=coef.values,
    title="Pengaruh Soal Lain terhadap Soal Terakhir"
)

st.plotly_chart(fig_reg, use_container_width=True)

st.info(f"R-squared: {round(model.rsquared,3)}")
