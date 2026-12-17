import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from cleaning import load_clean_data
from model import train_models, load_model, predict_student, FEATURE_COLS
from database import init_database, save_prediction, get_predictions
import warnings
warnings.filterwarnings('ignore')

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Prediksi Siswa | Student Analytics",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background-color: #0a0e1a !important;
    color: #e2e8f0 !important;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1629 0%, #0a0e1a 100%) !important;
    border-right: 1px solid rgba(99,102,241,0.2) !important;
}
section[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}
header[data-testid="stHeader"] { background: transparent !important; }
.main .block-container { padding: 1.5rem 2rem; max-width: 1600px; }

/* ── Hide default Streamlit sidebar nav links ── */
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] {
    display: none !important;
}

/* ── Custom Nav Links ── */
.nav-section-title {
    font-size: 0.68rem;
    font-weight: 700;
    color: #475569 !important;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    padding: 0.5rem 0 0.4rem 0;
    margin-bottom: 0.3rem;
}

/* Kustomisasi Desain st.page_link Agar Konsisten dengan Halaman Lain */
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
    background: rgba(99,102,241,0.08) !important;
    border: 1px solid rgba(99,102,241,0.15) !important;
    border-radius: 10px !important;
    padding: 0.6rem 1rem !important;
    margin-bottom: 0.4rem !important;
    color: #94a3b8 !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    transition: all 0.2s ease !important;
    display: flex !important;
    align-items: center !important;
    text-decoration: none !important;
}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {
    background: rgba(99,102,241,0.12) !important;
    color: #e2e8f0 !important;
}
/* Style penanda halaman aktif saat tombol berstatus disabled */
section[data-testid="stSidebar"] button[disabled] {
    background: rgba(99,102,241,0.18) !important;
    border-left: 3px solid #6366f1 !important;
    color: #c7d2fe !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}

/* ── Hero ── */
.hero-header {
    background: linear-gradient(135deg, #1e1b4b 0%, #1a2744 30%, #1e3a5f 60%, #1d4ed8 100%);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 20px 60px rgba(29,78,216,0.3);
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -50%; right: -10%;
    width: 400px; height: 400px;
    background: radial-gradient(circle, rgba(59,130,246,0.3) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-size: 2.4rem; font-weight: 800; color: #ffffff !important;
    margin: 0 0 0.5rem 0; letter-spacing: -0.5px; position: relative; z-index: 1;
}
.hero-subtitle {
    font-size: 1.05rem; color: rgba(255,255,255,0.80) !important;
    margin: 0; position: relative; z-index: 1;
}
.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.25);
    border-radius: 50px;
    padding: 0.3rem 1rem;
    font-size: 0.78rem; font-weight: 600;
    color: #bfdbfe !important;
    letter-spacing: 0.5px;
    margin-bottom: 1rem;
    position: relative; z-index: 1;
}

/* ── Metric Cards ── */
.metrics-row { display: flex; gap: 1.2rem; margin-bottom: 2rem; }
.metric-card {
    flex: 1;
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 16px;
    padding: 1.5rem 1.8rem;
    position: relative; overflow: hidden;
    transition: all 0.3s ease;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}
.metric-card::before {
    content: ''; position: absolute;
    top: 0; left: 0; right: 0; height: 3px;
    border-radius: 16px 16px 0 0;
}
.metric-card.blue::before  { background: linear-gradient(90deg, #6366f1, #8b5cf6); }
.metric-card.green::before { background: linear-gradient(90deg, #10b981, #34d399); }
.metric-card.purple::before{ background: linear-gradient(90deg, #8b5cf6, #a78bfa); }
.metric-card:hover {
    transform: translateY(-4px);
    border-color: rgba(99,102,241,0.5);
    box-shadow: 0 12px 40px rgba(99,102,241,0.2);
}
.metric-icon  { font-size: 2rem; margin-bottom: 0.8rem; display: block; }
.metric-label { font-size: 0.78rem; font-weight: 600; color: #94a3b8 !important; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 0.4rem; }
.metric-value { font-size: 2rem; font-weight: 800; color: #f1f5f9 !important; line-height: 1; margin-bottom: 0.3rem; }
.metric-sub   { font-size: 0.8rem; color: #64748b !important; }

/* ── Chart & Form Cards ── */
.chart-card {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid rgba(99,102,241,0.15);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}
.chart-title { font-size: 1.05rem; font-weight: 700; color: #e2e8f0 !important; margin-bottom: 0.3rem; }
.chart-subtitle { font-size: 0.8rem; color: #64748b !important; margin-bottom: 1rem; }

.form-card {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 16px;
    padding: 1.8rem;
    margin-bottom: 1.5rem;
}
.form-title {
    font-size: 1rem; font-weight: 700;
    color: #c7d2fe !important;
    margin-bottom: 1.2rem;
    border-bottom: 1px solid rgba(99,102,241,0.2);
    padding-bottom: 0.8rem;
}

/* ── Form widget text contrast ── */
label, .stSlider label, .stSelectbox label, .stNumberInput label {
    color: #cbd5e1 !important;
    font-weight: 500 !important;
}
div[data-baseweb="select"] > div {
    background-color: #1e293b !important;
    border-color: rgba(99,102,241,0.3) !important;
    color: #e2e8f0 !important;
}
div[data-baseweb="select"] span {
    color: #e2e8f0 !important;
}
div[data-baseweb="select"] svg { fill: #94a3b8 !important; }

/* Slider track */
div[data-testid="stSlider"] > div > div { background: #6366f1 !important; }
/* Slider value text */
div[data-testid="stSlider"] p {
    color: #c7d2fe !important;
    font-weight: 600 !important;
}
/* Number input */
input[type="number"] {
    background-color: #1e293b !important;
    color: #e2e8f0 !important;
    border-color: rgba(99,102,241,0.3) !important;
}

/* ── Predict Button ── */
.stButton > button {
    background: linear-gradient(135deg, #4338ca, #6366f1) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 0.8rem 2rem !important;
    width: 100% !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(99,102,241,0.4) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(99,102,241,0.5) !important;
}

/* ── Result boxes ── */
.result-pass {
    background: linear-gradient(135deg, #052e16 0%, #14532d 100%);
    border: 2px solid #10b981;
    border-radius: 20px; padding: 2rem; text-align: center;
    box-shadow: 0 0 40px rgba(16,185,129,0.25);
}
.result-fail {
    background: linear-gradient(135deg, #450a0a 0%, #7f1d1d 100%);
    border: 2px solid #ef4444;
    border-radius: 20px; padding: 2rem; text-align: center;
    box-shadow: 0 0 40px rgba(239,68,68,0.25);
}
.result-icon   { font-size: 4rem; margin-bottom: 1rem; display: block; }
.result-label { font-size: 1.8rem; font-weight: 800; margin-bottom: 0.5rem; }
.result-prob  { font-size: 1rem; color: rgba(255,255,255,0.85) !important; }

/* ── Info box ── */
.info-box {
    background: rgba(99,102,241,0.08);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-bottom: 1.5rem;
    font-size: 0.88rem;
    color: #c7d2fe !important;
    line-height: 1.7;
}

/* ── Dataframe text ── */
.stDataFrame, .stDataFrame * {
    color: #e2e8f0 !important;
}

/* ── Alert / success / warning ── */
div[data-testid="stAlert"] p {
    color: #e2e8f0 !important;
}
</style>
""", unsafe_allow_html=True)

# ─── SIDEBAR (NAVIGASI ST.PAGE_LINK) ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 1.5rem 0;">
        <div style="font-size:3rem; margin-bottom:0.5rem;">🎓</div>
        <div style="font-size:1.1rem; font-weight:800; color:#c7d2fe;">Student Analytics</div>
        <div style="font-size:0.75rem; color:#64748b; margin-top:0.3rem;">Pengantar Sains Data</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="nav-section-title">Navigasi</div>', unsafe_allow_html=True)

    # Menggunakan st.page_link yang dibungkus container agar aman dan konsisten
    with st.container():
        st.page_link("app.py", label="Dashboard Utama", icon="🏠")
        st.page_link("pages/prediksi.py", label="Prediksi Siswa", icon="🎯", disabled=True)
        st.page_link("pages/clustering.py", label="Clustering Siswa", icon="🔵")

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.72rem; color:#475569; text-align:center; line-height:1.6;">
        Proyek Akhir<br>Pengantar Sains Data<br>
        <span style="color:#6366f1;">2026</span>
    </div>
    """, unsafe_allow_html=True)

# ─── LOAD DATA & MODEL ───────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_all():
    init_database()
    df = load_clean_data()
    model, scaler = load_model()
    if model is None:
        results, best_name, best_acc, scaler = train_models(df)
        model, scaler = load_model()
    else:
        results, best_name, best_acc, _ = train_models(df)
    return model, scaler, df, results

with st.spinner("⚙️ Memuat model klasifikasi..."):
    model, scaler, df, results = load_all()

best_name = max(results, key=lambda k: results[k]['accuracy'])
best_acc  = results[best_name]['accuracy']

try:
    pred_count = len(get_predictions())
except:
    pred_count = 0

# ─── HERO HEADER ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <div class="hero-badge">🎯 KLASIFIKASI MACHINE LEARNING</div>
    <h1 class="hero-title">🎯 Prediksi Kelulusan Siswa</h1>
    <p class="hero-subtitle">Prediksi apakah siswa akan Lulus atau Tidak Lulus menggunakan algoritma klasifikasi terbaik</p>
</div>
""", unsafe_allow_html=True)

# ─── METRICS ─────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="metrics-row">
    <div class="metric-card blue">
        <span class="metric-icon">🏆</span>
        <div class="metric-label">Akurasi Model Terbaik</div>
        <div class="metric-value">{best_acc*100:.1f}%</div>
        <div class="metric-sub">Test set accuracy</div>
    </div>
    <div class="metric-card green">
        <span class="metric-icon">🤖</span>
        <div class="metric-label">Model Terbaik</div>
        <div class="metric-value" style="font-size:1.2rem;">{best_name}</div>
        <div class="metric-sub">Dipilih otomatis</div>
    </div>
    <div class="metric-card purple">
        <span class="metric-icon">📋</span>
        <div class="metric-label">Prediksi Tersimpan</div>
        <div class="metric-value">{pred_count}</div>
        <div class="metric-sub">Di database MySQL</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── INFO BOX ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="info-box">
    <strong>📚 Tentang Klasifikasi:</strong> Klasifikasi adalah teknik machine learning supervised yang memprediksi kategori dari data baru.
    Sistem ini menggunakan tiga algoritma — <strong>Logistic Regression</strong>, <strong>Random Forest</strong>, dan <strong>SVM</strong> —
    lalu memilih model dengan akurasi tertinggi secara otomatis. Target: G3 ≥ 10 = <span style="color:#34d399;">Lulus ✅</span>,
    G3 &lt; 10 = <span style="color:#f87171;">Tidak Lulus ❌</span>
</div>
""", unsafe_allow_html=True)

# ─── FORM & RESULT ───────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown('<div class="form-card">', unsafe_allow_html=True)
    st.markdown('<div class="form-title">📝 Input Data Siswa</div>', unsafe_allow_html=True)

    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            age       = st.slider("🎂 Umur", 15, 22, 17)
            studytime = st.slider("📚 Waktu Belajar/Minggu", 1, 4, 2,
                                  help="1=<2jam, 2=2-5jam, 3=5-10jam, 4=>10jam")
            goout     = st.slider("🚶 Frekuensi Keluar", 1, 5, 3,
                                  help="1=sangat jarang, 5=sangat sering")
            Medu      = st.selectbox("👩‍🎓 Pendidikan Ibu", [0,1,2,3,4],
                                     format_func=lambda x: ["Tidak Sekolah","SD","SMP","SMA","Sarjana"][x])
        with c2:
            sex      = st.selectbox("⚧ Jenis Kelamin", ["F","M"],
                                    format_func=lambda x: "Perempuan" if x=="F" else "Laki-laki")
            address  = st.selectbox("🏠 Alamat", ["U","R"],
                                    format_func=lambda x: "Kota (Urban)" if x=="U" else "Desa (Rural)")
            Fedu     = st.selectbox("👨‍🎓 Pendidikan Ayah", [0,1,2,3,4],
                                    format_func=lambda x: ["Tidak Sekolah","SD","SMP","SMA","Sarjana"][x])
            internet = st.selectbox("🌐 Akses Internet", ["yes","no"],
                                    format_func=lambda x: "Ada ✓" if x=="yes" else "Tidak Ada ✗")

        c3, c4 = st.columns(2)
        with c3:
            G1 = st.number_input("📊 Nilai G1 (Semester 1)", 0, 20, 10)
        with c4:
            G2 = st.number_input("📊 Nilai G2 (Semester 2)", 0, 20, 11)

        paid = st.selectbox("📖 Les Tambahan", ["yes","no"],
                            format_func=lambda x: "Ada ✓" if x=="yes" else "Tidak Ada ✗")

        submitted = st.form_submit_button("🚀 PREDIKSI SEKARANG", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_right:
    if submitted:
        input_data = {
            'age': age, 'studytime': studytime, 'failures': 0,
            'absences': 4, 'famrel': 3, 'freetime': 3,
            'goout': goout, 'Dalc': 1, 'Walc': 1, 'health': 3,
            'Medu': Medu, 'Fedu': Fedu, 'traveltime': 1,
            'G1': G1, 'G2': G2,
            'sex_M': 1 if sex == 'M' else 0,
            'address_U': 1 if address == 'U' else 0,
            'internet_yes': 1 if internet == 'yes' else 0,
            'higher_yes': 1
        }

        pred, prob = predict_student(input_data, model, scaler)

        if pred == 1:
            st.markdown(f"""
            <div class="result-pass">
                <span class="result-icon">✅</span>
                <div class="result-label" style="color:#34d399;">LULUS</div>
                <div class="result-prob">Tingkat Keyakinan: <strong>{prob*100:.1f}%</strong></div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-fail">
                <span class="result-icon">❌</span>
                <div class="result-label" style="color:#f87171;">TIDAK LULUS</div>
                <div class="result-prob">Tingkat Keyakinan: <strong>{prob*100:.1f}%</strong></div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Gauge Chart
        st.markdown('<div class="chart-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">⚡ Gauge Tingkat Keyakinan</div>', unsafe_allow_html=True)
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={'suffix': '%', 'font': {'size': 36, 'color': '#e2e8f0', 'family': 'Inter'}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': '#64748b', 'tickfont': {'color': '#64748b'}},
                'bar': {'color': '#10b981' if pred == 1 else '#ef4444', 'thickness': 0.25},
                'bgcolor': '#1e293b',
                'borderwidth': 0,
                'steps': [
                    {'range': [0,  40], 'color': 'rgba(239,68,68,0.1)'},
                    {'range': [40, 70], 'color': 'rgba(245,158,11,0.1)'},
                    {'range': [70,100], 'color': 'rgba(16,185,129,0.1)'}
                ],
                'threshold': {'line': {'color': '#6366f1', 'width': 3}, 'thickness': 0.75, 'value': 50}
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Inter', color='#94a3b8'),
            margin=dict(l=20, r=20, t=30, b=10),
            height=220
        )
        st.plotly_chart(fig_gauge, use_container_width=True, config={'displayModeBar': False})
        st.markdown('</div>', unsafe_allow_html=True)

        # Save to DB
        try:
            save_prediction({
                'age': age, 'studytime': studytime, 'goout': goout,
                'sex': sex, 'address': address, 'Medu': Medu, 'Fedu': Fedu,
                'G1': G1, 'G2': G2, 'internet': internet, 'paid': paid,
                'prediction': 'Lulus' if pred == 1 else 'Tidak Lulus',
                'probability': prob, 'model_used': best_name
            })
            st.success("✅ Hasil disimpan ke database MySQL")
        except Exception as e:
            st.warning(f"⚠️ Tidak dapat menyimpan ke MySQL: {e}")

    else:
        st.markdown("""
        <div style="height:100%; display:flex; flex-direction:column; justify-content:center; align-items:center;
             padding: 3rem; text-align:center;
             background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
             border: 1px dashed rgba(99,102,241,0.3); border-radius: 16px;">
            <div style="font-size:4rem; margin-bottom:1rem;">🎯</div>
            <div style="font-size:1.1rem; font-weight:700; color:#c7d2fe; margin-bottom:0.5rem;">Siap untuk Prediksi</div>
            <div style="font-size:0.85rem; color:#94a3b8;">Isi form di sebelah kiri lalu tekan tombol PREDIKSI SEKARANG</div>
        </div>
        """, unsafe_allow_html=True)

# ─── MODEL COMPARISON ────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="chart-card">', unsafe_allow_html=True)
st.markdown('<div class="chart-title">📊 Perbandingan Akurasi 3 Model Klasifikasi</div>', unsafe_allow_html=True)
st.markdown('<div class="chart-subtitle">Evaluasi performa model pada data test set</div>', unsafe_allow_html=True)

model_names = list(results.keys())
accs        = [results[m]['accuracy'] * 100 for m in model_names]
colors_bar  = ['#6366f1' if m != best_name else '#10b981' for m in model_names]

fig_cmp = go.Figure(go.Bar(
    x=model_names, y=accs,
    marker=dict(color=colors_bar, line=dict(width=0)),
    text=[f"{a:.1f}%" for a in accs],
    textposition='outside',
    textfont=dict(color='#e2e8f0', size=14, family='Inter')
))
fig_cmp.update_layout(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='Inter', color='#94a3b8'),
    margin=dict(l=10, r=10, t=30, b=10),
    height=280,
    xaxis=dict(gridcolor='rgba(99,102,241,0.1)', tickfont=dict(color='#e2e8f0')),
    yaxis=dict(gridcolor='rgba(99,102,241,0.1)', range=[0, 115], title="Akurasi (%)", tickfont=dict(color='#e2e8f0')),
    annotations=[dict(
        x=best_name, y=max(accs)+8,
        text="🏆 Terbaik", showarrow=False,
        font=dict(color='#34d399', size=12, family='Inter')
    )]
)
st.plotly_chart(fig_cmp, use_container_width=True, config={'displayModeBar': False})
st.markdown('</div>', unsafe_allow_html=True)

# ─── HISTORY TABLE ───────────────────────────────────────────────────────────────
st.markdown('<div class="chart-card">', unsafe_allow_html=True)
st.markdown('<div class="chart-title">📋 Riwayat Prediksi Tersimpan</div>', unsafe_allow_html=True)
st.markdown('<div class="chart-subtitle">50 prediksi terakhir dari database MySQL</div>', unsafe_allow_html=True)

try:
    hist_df = get_predictions()
    if hist_df is not None and not hist_df.empty:
        show_cols = [c for c in ['id','age','sex','G1','G2','studytime','prediction','probability','model_used','created_at']
                     if c in hist_df.columns]
        st.dataframe(
            hist_df[show_cols].style.applymap(
                lambda v: 'color: #34d399; font-weight:600' if v == 'Lulus'
                else ('color: #f87171; font-weight:600' if v == 'Tidak Lulus' else ''),
                subset=['prediction'] if 'prediction' in show_cols else []
            ),
            use_container_width=True,
            height=300
        )
    else:
        st.info("Belum ada riwayat prediksi. Lakukan prediksi pertama Anda!")
except Exception as e:
    st.warning(f"Tidak dapat mengambil riwayat dari MySQL: {e}")

st.markdown('</div>', unsafe_allow_html=True)

# ─── FOOTER ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding: 2rem 0 1rem 0; color:#334155; font-size:0.8rem;">
    🎯 Machine Learning Classification · Student Performance Analytics · Proyek Akhir Pengantar Sains Data · 2026
</div>
""", unsafe_allow_html=True)