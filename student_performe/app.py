import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os, sys

sys.path.insert(0, os.path.dirname(__file__))

from cleaning import load_clean_data, run_cleaning
from model import train_models, load_model
from clustering_model import train_kmeans, load_kmeans
from database import init_database, save_raw_data, save_clean_data
import warnings
warnings.filterwarnings('ignore')

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dashboard Sains Data Siswa",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── GLOBAL CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background-color: #0a0e1a !important;
    color: #e2e8f0 !important;
}

/* ── SIDEBAR ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1629 0%, #0a0e1a 100%) !important;
    border-right: 1px solid rgba(99,102,241,0.2) !important;
}
section[data-testid="stSidebar"] .block-container { padding-top: 2rem; }

/* Semua teks dalam sidebar jadi terang */
section[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}

/* Sembunyikan page links bawaan streamlit di bagian atas sidebar */
section[data-testid="stSidebar"] [data-testid="stSidebarNavItems"] {
    display: none !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] {
    display: none !important;
}

/* Page link styling (navigasi manual) */
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
    background: rgba(99,102,241,0.08) !important;
    border: 1px solid rgba(99,102,241,0.15) !important;
    border-radius: 10px !important;
    padding: 0.6rem 1rem !important;
    margin-bottom: 0.4rem !important;
    color: #c7d2fe !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
    transition: all 0.2s ease !important;
    display: flex !important;
    align-items: center !important;
}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {
    background: rgba(99,102,241,0.2) !important;
    border-color: rgba(99,102,241,0.4) !important;
    color: #ffffff !important;
}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"] {
    background: rgba(99,102,241,0.25) !important;
    border-color: rgba(99,102,241,0.5) !important;
    color: #ffffff !important;
}

/* Hide default header */
header[data-testid="stHeader"] { background: transparent !important; }

/* Main content */
.main .block-container {
    padding: 1.5rem 2rem;
    max-width: 1600px;
}

/* ── HERO HEADER ── */
.hero-header {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 30%, #4338ca 60%, #6366f1 100%);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 20px 60px rgba(99,102,241,0.3);
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -50%; right: -10%;
    width: 400px; height: 400px;
    background: radial-gradient(circle, rgba(139,92,246,0.3) 0%, transparent 70%);
    border-radius: 50%;
    pointer-events: none;
}
.hero-header::after {
    content: '';
    position: absolute;
    bottom: -30%; left: 20%;
    width: 250px; height: 250px;
    background: radial-gradient(circle, rgba(59,130,246,0.2) 0%, transparent 70%);
    border-radius: 50%;
    pointer-events: none;
}
.hero-title {
    font-size: 2.4rem;
    font-weight: 800;
    color: #ffffff !important;
    margin: 0 0 0.5rem 0;
    letter-spacing: -0.5px;
    position: relative;
    z-index: 10;
    text-shadow: 0 2px 10px rgba(0,0,0,0.3);
}
.hero-subtitle {
    font-size: 1.05rem;
    color: rgba(255,255,255,0.9) !important;
    margin: 0;
    font-weight: 400;
    position: relative;
    z-index: 10;
    text-shadow: 0 1px 6px rgba(0,0,0,0.3);
}
.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.3);
    border-radius: 50px;
    padding: 0.3rem 1rem;
    font-size: 0.78rem;
    font-weight: 600;
    color: #ffffff !important;
    letter-spacing: 0.5px;
    margin-bottom: 1rem;
    position: relative;
    z-index: 10;
}

/* ── METRIC CARDS ── */
.metrics-row { display: flex; gap: 1.2rem; margin-bottom: 2rem; }
.metric-card {
    flex: 1;
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 16px;
    padding: 1.5rem 1.8rem;
    position: relative;
    overflow: hidden;
    transition: all 0.3s ease;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: 16px 16px 0 0;
}
.metric-card.blue::before   { background: linear-gradient(90deg, #6366f1, #8b5cf6); }
.metric-card.green::before  { background: linear-gradient(90deg, #10b981, #34d399); }
.metric-card.orange::before { background: linear-gradient(90deg, #f59e0b, #fbbf24); }
.metric-card.purple::before { background: linear-gradient(90deg, #8b5cf6, #a78bfa); }
.metric-card:hover {
    transform: translateY(-4px);
    border-color: rgba(99,102,241,0.5);
    box-shadow: 0 12px 40px rgba(99,102,241,0.2);
}
.metric-icon  { font-size: 2rem; margin-bottom: 0.8rem; display: block; }
.metric-label {
    font-size: 0.78rem; font-weight: 600;
    color: #94a3b8 !important;
    text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 0.4rem;
}
.metric-value {
    font-size: 2.2rem; font-weight: 800;
    color: #f1f5f9 !important;
    line-height: 1; margin-bottom: 0.3rem;
}
.metric-sub {
    font-size: 0.8rem;
    color: #94a3b8 !important;
    font-weight: 400;
}

/* ── CHART CARDS ── */
.chart-card {
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid rgba(99,102,241,0.15);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    transition: all 0.3s ease;
}
.chart-card:hover {
    border-color: rgba(99,102,241,0.3);
    box-shadow: 0 8px 30px rgba(99,102,241,0.1);
}
.chart-title {
    font-size: 1.05rem; font-weight: 700;
    color: #f1f5f9 !important;
    margin-bottom: 0.3rem;
}
.chart-subtitle {
    font-size: 0.8rem;
    color: #94a3b8 !important;
    margin-bottom: 1rem;
}

/* ── SECTION DIVIDER ── */
.section-divider {
    display: flex; align-items: center; gap: 1rem;
    margin: 2rem 0 1.5rem 0;
}
.section-divider-line {
    flex: 1; height: 1px;
    background: linear-gradient(90deg, rgba(99,102,241,0.4), transparent);
}
.section-divider-text {
    font-size: 0.85rem; font-weight: 700;
    color: #818cf8 !important;
    text-transform: uppercase; letter-spacing: 1.5px; white-space: nowrap;
}

/* ── SIDEBAR NAV TITLE ── */
.nav-title {
    font-size: 0.7rem; font-weight: 700;
    color: #94a3b8 !important;
    text-transform: uppercase; letter-spacing: 1.5px;
    padding: 0.5rem 0; margin-bottom: 0.5rem;
}

/* Plotly */
.js-plotly-plot { border-radius: 12px; }

/* Streamlit overrides */
div[data-testid="stMetric"] { background: transparent !important; }
.stSpinner > div { border-top-color: #6366f1 !important; }
div[data-baseweb="select"] > div {
    background-color: #1e293b !important;
    border-color: rgba(99,102,241,0.3) !important;
    color: #e2e8f0 !important;
}

/* Fix tabel streamlit supaya teksnya kelihatan */
[data-testid="stDataFrame"] * {
    color: #e2e8f0 !important;
}
.stDataFrame thead th {
    background-color: #1e293b !important;
    color: #c7d2fe !important;
}
.stDataFrame tbody td {
    background-color: #0f172a !important;
    color: #e2e8f0 !important;
}
/* Fix expander / text di area putih */
[data-testid="stExpander"] {
    background: #1e293b !important;
    border-color: rgba(99,102,241,0.2) !important;
}
[data-testid="stExpander"] * {
    color: #e2e8f0 !important;
}
</style>
""", unsafe_allow_html=True)

# ─── INIT SESSION ────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def initialize_app():
    init_database()
    if not os.path.exists(os.path.join(os.path.dirname(__file__), 'data', 'student_data_clean.csv')):
        run_cleaning()
    df_clean = load_clean_data()
    try:
        save_clean_data(df_clean)
    except:
        pass
    return df_clean

@st.cache_resource(show_spinner=False)
def get_models():
    df = load_clean_data()
    model, scaler = load_model()
    if model is None:
        results, best_name, best_acc, scaler = train_models(df)
        model, scaler = load_model()
        return model, scaler, best_name, best_acc, results
    else:
        results, best_name, best_acc, _ = train_models(df)
        return model, scaler, best_name, best_acc, results

# ─── SIDEBAR ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 1.5rem 0;">
        <div style="font-size:3rem; margin-bottom:0.5rem;">🎓</div>
        <div style="font-size:1.1rem; font-weight:800; color:#c7d2fe;">Student Analytics</div>
        <div style="font-size:0.75rem; color:#94a3b8; margin-top:0.3rem;">Pengantar Sains Data</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="nav-title">Navigasi</div>', unsafe_allow_html=True)
    st.page_link("app.py",                label="🏠  Dashboard Utama")
    st.page_link("pages/prediksi.py",     label="🎯  Prediksi Siswa")
    st.page_link("pages/clustering.py",   label="🔵  Clustering Siswa")

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.72rem; color:#475569; text-align:center; line-height:1.6;">
        Proyek Akhir<br>Pengantar Sains Data<br>
        <span style="color:#6366f1;">2026</span>
    </div>
    """, unsafe_allow_html=True)

# ─── INIT DATA ───────────────────────────────────────────────────────────────────
with st.spinner("⚙️ Memuat data dan inisialisasi sistem..."):
    df = initialize_app()

# ─── HERO HEADER ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <div class="hero-badge">📊 PENGANTAR SAINS DATA</div>
    <h1 class="hero-title">🎓 Dashboard Performa Siswa</h1>
    <p class="hero-subtitle">Analisis komprehensif data akademik siswa menggunakan Machine Learning & Data Science</p>
</div>
""", unsafe_allow_html=True)

# ─── METRICS ─────────────────────────────────────────────────────────────────────
total     = len(df)
avg_g3    = df['G3'].mean()
pct_pass  = (df['passed'].sum() / total * 100) if 'passed' in df.columns else 0
avg_study = df['studytime'].mean() if 'studytime' in df.columns else 0

st.markdown(f"""
<div class="metrics-row">
    <div class="metric-card blue">
        <span class="metric-icon">👥</span>
        <div class="metric-label">Total Siswa</div>
        <div class="metric-value">{total:,}</div>
        <div class="metric-sub">Setelah data cleaning</div>
    </div>
    <div class="metric-card green">
        <span class="metric-icon">📊</span>
        <div class="metric-label">Rata-rata Nilai Akhir</div>
        <div class="metric-value">{avg_g3:.1f}</div>
        <div class="metric-sub">Nilai G3 (skala 0–20)</div>
    </div>
    <div class="metric-card orange">
        <span class="metric-icon">🏆</span>
        <div class="metric-label">Persentase Lulus</div>
        <div class="metric-value">{pct_pass:.1f}%</div>
        <div class="metric-sub">G3 ≥ 10 dinyatakan lulus</div>
    </div>
    <div class="metric-card purple">
        <span class="metric-icon">⏰</span>
        <div class="metric-label">Rata-rata Waktu Belajar</div>
        <div class="metric-value">{avg_study:.1f}</div>
        <div class="metric-sub">Jam/minggu (skala 1–4)</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── CHART ROW 1 ─────────────────────────────────────────────────────────────────
st.markdown('<div class="section-divider"><div class="section-divider-line"></div><div class="section-divider-text">📈 Visualisasi Data</div><div class="section-divider-line" style="background:linear-gradient(90deg,transparent,rgba(99,102,241,0.4));"></div></div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='Inter', color='#94a3b8', size=12),
    title_font=dict(family='Inter', color='#e2e8f0', size=14),
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#94a3b8')),
    xaxis=dict(gridcolor='rgba(99,102,241,0.1)', zerolinecolor='rgba(99,102,241,0.1)'),
    yaxis=dict(gridcolor='rgba(99,102,241,0.1)', zerolinecolor='rgba(99,102,241,0.1)')
)

# Chart 1: Distribusi Tingkat Nilai
with col1:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">📊 Distribusi Tingkat Nilai</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Kategori nilai siswa berdasarkan skor G3</div>', unsafe_allow_html=True)

    def grade_label(g):
        if g >= 17: return 'A'
        elif g >= 14: return 'B'
        elif g >= 10: return 'C'
        elif g >= 7:  return 'D'
        else:         return 'E'

    df['grade'] = df['G3'].apply(grade_label)
    grade_counts = df['grade'].value_counts().reindex(['A','B','C','D','E'], fill_value=0).reset_index()
    grade_counts.columns = ['Grade', 'Jumlah']

    colors = ['#6366f1','#8b5cf6','#06b6d4','#f59e0b','#ef4444']
    fig1 = go.Figure(go.Bar(
        x=grade_counts['Grade'], y=grade_counts['Jumlah'],
        marker=dict(color=colors, line=dict(width=0)),
        text=grade_counts['Jumlah'], textposition='outside',
        textfont=dict(color='#e2e8f0', size=13, family='Inter')
    ))
    fig1.update_layout(**PLOTLY_LAYOUT, height=300,
        xaxis_title="Kategori Nilai", yaxis_title="Jumlah Siswa")
    st.plotly_chart(fig1, use_container_width=True, config={'displayModeBar': False})
    st.markdown('</div>', unsafe_allow_html=True)

# Chart 2: Top 5 Faktor Berpengaruh
with col2:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">🔍 Top 5 Faktor Paling Berpengaruh</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Korelasi fitur terhadap nilai akhir G3</div>', unsafe_allow_html=True)

    num_df = df.select_dtypes(include=[np.number])
    if 'G3' in num_df.columns:
        corr = num_df.corr()['G3'].drop('G3').abs().sort_values(ascending=False).head(5)
        fig2 = go.Figure(go.Bar(
            y=corr.index.tolist(), x=corr.values,
            orientation='h',
            marker=dict(
                color=corr.values,
                colorscale=[[0,'#4338ca'],[0.5,'#8b5cf6'],[1,'#06b6d4']],
                showscale=False, line=dict(width=0)
            ),
            text=[f"{v:.3f}" for v in corr.values],
            textposition='outside',
            textfont=dict(color='#e2e8f0', size=11)
        ))
        fig2.update_layout(**PLOTLY_LAYOUT, height=300,
            xaxis_title="Korelasi Absolut", yaxis_title="")
        st.plotly_chart(fig2, use_container_width=True, config={'displayModeBar': False})
    st.markdown('</div>', unsafe_allow_html=True)

# ─── CHART ROW 2 ─────────────────────────────────────────────────────────────────
col3, col4 = st.columns(2)

with col3:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">📈 Tren Nilai Berdasarkan Waktu Belajar</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Rata-rata G3 per kategori waktu belajar mingguan</div>', unsafe_allow_html=True)

    if 'studytime' in df.columns:
        tren = df.groupby('studytime')['G3'].mean().reset_index()
        tren.columns = ['Waktu Belajar', 'Rata-rata G3']
        label_map = {1:'<2 jam', 2:'2–5 jam', 3:'5–10 jam', 4:'>10 jam'}
        tren['Label'] = tren['Waktu Belajar'].map(label_map)

        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=tren['Label'], y=tren['Rata-rata G3'],
            mode='lines+markers+text',
            line=dict(color='#6366f1', width=3, shape='spline'),
            marker=dict(size=10, color='#8b5cf6', line=dict(color='#c7d2fe', width=2)),
            fill='tozeroy', fillcolor='rgba(99,102,241,0.1)',
            text=[f"{v:.1f}" for v in tren['Rata-rata G3']],
            textposition='top center',
            textfont=dict(color='#e2e8f0', size=12)
        ))
        fig3.update_layout(**PLOTLY_LAYOUT, height=300,
            xaxis_title="Kategori Waktu Belajar", yaxis_title="Rata-rata Nilai G3")
        st.plotly_chart(fig3, use_container_width=True, config={'displayModeBar': False})
    st.markdown('</div>', unsafe_allow_html=True)

with col4:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">🍩 Distribusi Lulus vs Tidak Lulus</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Proporsi kelulusan berdasarkan nilai G3 ≥ 10</div>', unsafe_allow_html=True)

    if 'passed' in df.columns:
        pass_counts = df['passed'].value_counts()
        labels = ['Lulus ✅', 'Tidak Lulus ❌']
        values = [pass_counts.get(1, 0), pass_counts.get(0, 0)]

        fig4 = go.Figure(go.Pie(
            labels=labels, values=values, hole=0.6,
            marker=dict(colors=['#10b981','#ef4444'], line=dict(color='#0a0e1a', width=3)),
            textfont=dict(color='#e2e8f0', size=13, family='Inter'),
            textinfo='label+percent'
        ))
        fig4.update_layout(
            **PLOTLY_LAYOUT, height=300,
            annotations=[dict(
                text=f"<b>{values[0]/(values[0]+values[1])*100:.0f}%</b><br>Lulus",
                x=0.5, y=0.5, font_size=16, showarrow=False,
                font=dict(color='#e2e8f0', family='Inter')
            )],
            showlegend=True
        )
        st.plotly_chart(fig4, use_container_width=True, config={'displayModeBar': False})
    st.markdown('</div>', unsafe_allow_html=True)

# ─── HEATMAP ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="chart-card">', unsafe_allow_html=True)
st.markdown('<div class="chart-title">🌡️ Heatmap Korelasi Antar Fitur</div>', unsafe_allow_html=True)
st.markdown('<div class="chart-subtitle">Matriks korelasi Pearson seluruh fitur numerik – semakin gelap semakin kuat korelasinya</div>', unsafe_allow_html=True)

num_cols_heat = [c for c in ['G1','G2','G3','studytime','failures','absences','famrel','freetime','goout','health','Medu','Fedu'] if c in df.columns]
corr_matrix = df[num_cols_heat].corr().round(2)

fig5 = go.Figure(go.Heatmap(
    z=corr_matrix.values,
    x=corr_matrix.columns.tolist(),
    y=corr_matrix.index.tolist(),
    colorscale=[[0,'#1e1b4b'],[0.5,'#4338ca'],[1,'#06b6d4']],
    zmid=0,
    text=corr_matrix.values,
    texttemplate="%{text:.2f}",
    textfont=dict(size=10, color='white'),
    hoverongaps=False,
    showscale=True,
    colorbar=dict(tickfont=dict(color='#94a3b8'), outlinecolor='rgba(0,0,0,0)')
))
fig5.update_layout(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='Inter', color='#94a3b8', size=11),
    margin=dict(l=0, r=0, t=10, b=0),
    height=420,
    xaxis=dict(tickangle=-30, tickfont=dict(color='#94a3b8')),
    yaxis=dict(tickfont=dict(color='#94a3b8'))
)
st.plotly_chart(fig5, use_container_width=True, config={'displayModeBar': False})
st.markdown('</div>', unsafe_allow_html=True)

# ─── FOOTER ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding: 2rem 0 1rem 0; color:#475569; font-size:0.8rem;">
    🎓 Student Performance Analytics · Proyek Akhir Pengantar Sains Data · 2026
</div>
""", unsafe_allow_html=True)