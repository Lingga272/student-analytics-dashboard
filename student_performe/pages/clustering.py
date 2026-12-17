import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from cleaning import load_clean_data
from clustering_model import (
    train_kmeans, load_kmeans, compute_elbow,
    get_cluster_label, get_cluster_description, CLUSTER_FEATURES
)
from database import init_database, save_clustering_results
import warnings
warnings.filterwarnings('ignore')

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Clustering Siswa | Student Analytics",
    page_icon="🔵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── CSS ─────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
*, *::before, *::after { box-sizing: border-box; }
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background-color: #0a0e1a !important;
    color: #e2e8f0 !important;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f1629 0%, #0a0e1a 100%) !important;
    border-right: 1px solid rgba(99,102,241,0.2) !important;
}
header[data-testid="stHeader"] { background: transparent !important; }
.main .block-container { padding: 1.5rem 2rem; max-width: 1600px; }

/* ── Hide default Streamlit sidebar nav links ── */
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] {
    display: none !important;
}

/* ── FIX: Teks Menu Navigasi Sidebar Dipaksa Putih Bersih ── */
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {
    background: rgba(99,102,241,0.08) !important;
    border: 1px solid rgba(99,102,241,0.15) !important;
    border-radius: 10px !important;
    padding: 0.6rem 1rem !important;
    margin-bottom: 0.4rem !important;
    color: #ffffff !important; /* FIX: Mengubah teks menu aktif/biasa menjadi putih */
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    transition: all 0.2s ease !important;
    display: flex !important;
    align-items: center !important;
    text-decoration: none !important;
}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] * {
    color: #ffffff !important; /* Memastikan elemen internal teks/icon ikut putih */
}
section[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {
    background: rgba(99,102,241,0.18) !important;
    color: #ffffff !important;
}
section[data-testid="stSidebar"] button[disabled] {
    background: rgba(6,182,212,0.12) !important;
    border-left: 3px solid #06b6d4 !important;
    color: #67e8f9 !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}

/* ── Hero Header & Judul Utama Terang ── */
.hero-header {
    background: linear-gradient(135deg, #0c1a2e 0%, #0f2b4a 30%, #0f3460 60%, #1565c0 100%);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 20px 60px rgba(21,101,192,0.3);
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -50%; right: -10%;
    width: 400px; height: 400px;
    background: radial-gradient(circle, rgba(6,182,212,0.3) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title { 
    font-size: 2.4rem; 
    font-weight: 800; 
    color: #ffffff !important; 
    text-shadow: 0 2px 10px rgba(0,0,0,0.4); 
    margin: 0 0 0.5rem 0; 
    letter-spacing: -0.5px; 
    position: relative; 
    z-index: 1; 
}
.hero-subtitle { font-size: 1.05rem; color: rgba(255,255,255,0.85) !important; margin: 0; position: relative; z-index: 1; }
.hero-badge { display: inline-block; background: rgba(255,255,255,0.15); border: 1px solid rgba(255,255,255,0.25); border-radius: 50px; padding: 0.3rem 1rem; font-size: 0.78rem; font-weight: 600; color: #bae6fd; letter-spacing: 0.5px; margin-bottom: 1rem; position: relative; z-index: 1; }

/* ── Metric Cards ── */
.metrics-row { display: flex; gap: 1.2rem; margin-bottom: 2rem; }
.metric-card { flex: 1; background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); border: 1px solid rgba(99,102,241,0.2); border-radius: 16px; padding: 1.5rem 1.8rem; position: relative; overflow: hidden; transition: all 0.3s ease; box-shadow: 0 4px 20px rgba(0,0,0,0.3); }
.metric-card::before { content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px; border-radius: 16px 16px 0 0; }
.metric-card.blue::before { background: linear-gradient(90deg, #06b6d4, #3b82f6); }
.metric-card.green::before { background: linear-gradient(90deg, #10b981, #34d399); }
.metric-card.purple::before { background: linear-gradient(90deg, #8b5cf6, #a78bfa); }
.metric-card:hover { transform: translateY(-4px); border-color: rgba(6,182,212,0.5); box-shadow: 0 12px 40px rgba(6,182,212,0.2); }
.metric-icon { font-size: 2rem; margin-bottom: 0.8rem; display: block; }
.metric-label { font-size: 0.78rem; font-weight: 600; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 0.4rem; }
.metric-value { font-size: 2rem; font-weight: 800; color: #f1f5f9; line-height: 1; margin-bottom: 0.3rem; }
.metric-sub { font-size: 0.8rem; color: #64748b; }

/* ── Chart & Content Cards ── */
.chart-card { background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); border: 1px solid rgba(6,182,212,0.15); border-radius: 16px; padding: 1.5rem; margin-bottom: 1.5rem; box-shadow: 0 4px 20px rgba(0,0,0,0.3); }
.chart-title { font-size: 1.05rem; font-weight: 700; color: #e2e8f0; margin-bottom: 0.3rem; }
.chart-subtitle { font-size: 0.8rem; color: #64748b; margin-bottom: 1rem; }

/* ── Kontras Teks Tabel Kontainer ── */
div[data-testid="stDataFrame"] *, div[data-testid="stTable"] * {
    color: inherit !important;
}
div[data-testid="stDataFrame"] [data-testid="stTableDataCell"] {
    color: #e2e8f0 !important;
}

/* ── Cluster Summary Cards ── */
.cluster-card { border-radius: 16px; padding: 1.5rem; margin-bottom: 1rem; transition: all 0.3s ease; color: #ffffff !important; }
.cluster-card:hover { transform: translateY(-3px); }
.cluster-card.c0 { background: linear-gradient(135deg, #052e16 0%, #14532d 100%); border: 1px solid #10b981; box-shadow: 0 4px 20px rgba(16,185,129,0.15); }
.cluster-card.c1 { background: linear-gradient(135deg, #1e1b4b 0%, #312e81 100%); border: 1px solid #6366f1; box-shadow: 0 4px 20px rgba(99,102,241,0.15); }
.cluster-card.c2 { background: linear-gradient(135deg, #450a0a 0%, #7f1d1d 100%); border: 1px solid #ef4444; box-shadow: 0 4px 20px rgba(239,68,68,0.15); }
.cluster-icon { font-size: 2.5rem; margin-bottom: 0.8rem; display: block; }
.cluster-name { font-size: 1.15rem; font-weight: 800; margin-bottom: 0.5rem; }
.cluster-desc { font-size: 0.83rem; color: rgba(255,255,255,0.85) !important; line-height: 1.6; }
.cluster-count { display: inline-block; background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.15); border-radius: 50px; padding: 0.2rem 0.8rem; font-size: 0.75rem; font-weight: 700; margin-top: 0.8rem; color: #ffffff !important; }

.info-box { background: rgba(6,182,212,0.08); border: 1px solid rgba(6,182,212,0.25); border-radius: 12px; padding: 1.2rem 1.5rem; margin-bottom: 1.5rem; font-size: 0.88rem; color: #bae6fd; line-height: 1.7; }
.nav-title { font-size: 0.7rem; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 1.5px; padding: 0.5rem 0; margin-bottom: 0.5rem; }

.section-divider { display: flex; align-items: center; gap: 1rem; margin: 2rem 0 1.5rem 0; }
.section-divider-line { flex: 1; height: 1px; background: linear-gradient(90deg, rgba(6,182,212,0.4), transparent); }
.section-divider-text { font-size: 0.85rem; font-weight: 700; color: #06b6d4; text-transform: uppercase; letter-spacing: 1.5px; white-space: nowrap; }
</style>
""", unsafe_allow_html=True)

# ─── SIDEBAR (NAVIGASI) — Teks Judul Menu Utama Putih Bersih ───────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 1.5rem 0;">
        <div style="font-size:3rem; margin-bottom:0.5rem;">🎓</div>
        <div style="font-size:1.15rem; font-weight:800; color:#ffffff;">Student Analytics</div>
        <div style="font-size:0.75rem; color:#64748b; margin-top:0.3rem;">Pengantar Sains Data</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="nav-title">Navigasi</div>', unsafe_allow_html=True)
    
    with st.container():
        st.page_link("app.py", label="Dashboard Utama", icon="🏠")
        st.page_link("pages/prediksi.py", label="Prediksi Siswa", icon="🎯")
        st.page_link("pages/clustering.py", label="Clustering Siswa", icon="🔵", disabled=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.72rem; color:#475569; text-align:center; line-height:1.6;">
        Proyek Akhir<br>Pengantar Sains Data<br>
        <span style="color:#06b6d4;">2026</span>
    </div>
    """, unsafe_allow_html=True)

# ─── LOAD DATA & RUN CLUSTERING ─────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def run_all_clustering():
    init_database()
    df = load_clean_data()
    k_vals, inertias = compute_elbow(df)
    kmeans, result_df, sil_score = train_kmeans(df, n_clusters=3)
    try:
        save_clustering_results(result_df)
    except:
        pass
    return df, k_vals, inertias, result_df, sil_score

with st.spinner("🔵 Menjalankan K-Means Clustering..."):
    df, k_vals, inertias, result_df, sil_score = run_all_clustering()

n_clusters = result_df['cluster'].nunique()
largest_cluster = result_df['cluster'].value_counts().iloc[0]

# ─── HERO HEADER ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <div class="hero-badge">🔵 K-MEANS CLUSTERING</div>
    <h1 class="hero-title">🔵 Clustering Siswa</h1>
    <p class="hero-subtitle">Pengelompokan otomatis siswa ke dalam cluster berdasarkan kemiripan profil akademik menggunakan K-Means</p>
</div>
""", unsafe_allow_html=True)

# ─── METRICS ─────────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="metrics-row">
    <div class="metric-card blue">
        <span class="metric-icon">🔵</span>
        <div class="metric-label">Jumlah Cluster</div>
        <div class="metric-value">{n_clusters}</div>
        <div class="metric-sub">K = 3 kelompok siswa</div>
    </div>
    <div class="metric-card green">
        <span class="metric-icon">👥</span>
        <div class="metric-label">Siswa Cluster Terbesar</div>
        <div class="metric-value">{largest_cluster}</div>
        <div class="metric-sub">Jumlah terbanyak per cluster</div>
    </div>
    <div class="metric-card purple">
        <span class="metric-icon">📐</span>
        <div class="metric-label">Silhouette Score</div>
        <div class="metric-value">{sil_score:.3f}</div>
        <div class="metric-sub">Kualitas clustering (0–1)</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── INFO BOX ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="info-box">
    <strong>📚 Tentang K-Means Clustering:</strong> K-Means adalah algoritma unsupervised learning yang mengelompokkan data berdasarkan kemiripan fitur.
    Setiap siswa dimasukkan ke dalam salah satu dari 3 cluster berdasarkan profil akademik mereka (nilai, waktu belajar, absensi, dll).
    <strong>Silhouette Score</strong> mengukur seberapa baik kualitas clustering (mendekati 1.0 = sangat baik).
    Visualisasi menggunakan <strong>PCA 2D</strong> untuk mereduksi dimensi data.
</div>
""", unsafe_allow_html=True)

# ─── CHART ROW 1: Elbow + Scatter ────────────────────────────────────────────────
st.markdown('<div class="section-divider"><div class="section-divider-line"></div><div class="section-divider-text">📊 Visualisasi Clustering</div><div class="section-divider-line" style="background:linear-gradient(90deg,transparent,rgba(6,182,212,0.4));"></div></div>', unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='Inter', color='#94a3b8', size=12),
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#94a3b8')),
    xaxis=dict(gridcolor='rgba(6,182,212,0.1)', zerolinecolor='rgba(6,182,212,0.1)'),
    yaxis=dict(gridcolor='rgba(6,182,212,0.1)', zerolinecolor='rgba(6,182,212,0.1)')
)

col1, col2 = st.columns(2)

# Chart 1: Elbow Method
with col1:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">📐 Elbow Method — Menentukan K Optimal</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Inertia (within-cluster sum of squares) vs jumlah cluster</div>', unsafe_allow_html=True)

    fig_elbow = go.Figure()
    fig_elbow.add_trace(go.Scatter(
        x=k_vals, y=inertias,
        mode='lines+markers',
        line=dict(color='#06b6d4', width=3, shape='spline'),
        marker=dict(size=10, color='#06b6d4', line=dict(color='#bae6fd', width=2)),
        fill='tozeroy', fillcolor='rgba(6,182,212,0.08)',
        name='Inertia'
    ))
    idx3 = k_vals.index(3) if 3 in k_vals else 1
    fig_elbow.add_trace(go.Scatter(
        x=[3], y=[inertias[idx3]],
        mode='markers',
        marker=dict(size=16, color='#f59e0b', symbol='star', line=dict(color='#fbbf24', width=2)),
        name='K=3 (dipilih)'
    ))
    fig_elbow.update_layout(**PLOTLY_LAYOUT, height=300,
        xaxis_title="Jumlah Cluster (K)", yaxis_title="Inertia")
    st.plotly_chart(fig_elbow, use_container_width=True, config={'displayModeBar': False})
    st.markdown('</div>', unsafe_allow_html=True)

# Chart 2: PCA Scatter
with col2:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">🔵 Sebaran Siswa per Cluster (PCA 2D)</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Visualisasi cluster dalam ruang 2 dimensi dengan PCA</div>', unsafe_allow_html=True)

    CLUSTER_COLORS = {0: '#10b981', 1: '#6366f1', 2: '#ef4444'}
    CLUSTER_LABELS = {0: 'Cluster 0 — Berprestasi', 1: 'Cluster 1 — Rata-rata', 2: 'Cluster 2 — Perlu Perhatian'}

    scatter_traces = []
    for c in sorted(result_df['cluster'].unique()):
        sub = result_df[result_df['cluster'] == c]
        hover_text = sub.apply(
            lambda r: f"G3: {r.get('G3','-'):.0f}<br>Belajar: {r.get('studytime','-')}<br>Absensi: {r.get('absences','-')}",
            axis=1
        )
        scatter_traces.append(go.Scatter(
            x=sub['PCA1'], y=sub['PCA2'],
            mode='markers',
            name=CLUSTER_LABELS.get(c, f'Cluster {c}'),
            text=hover_text,
            hovertemplate='%{text}<extra>' + CLUSTER_LABELS.get(c, f'Cluster {c}') + '</extra>',
            marker=dict(
                size=9, color=CLUSTER_COLORS.get(c, '#888'),
                line=dict(width=0.5, color='rgba(255,255,255,0.3)'),
                opacity=0.85
            )
        ))

    fig_scatter = go.Figure(data=scatter_traces)
    fig_scatter.update_layout(**PLOTLY_LAYOUT, height=300,
        xaxis_title="PCA Komponen 1", yaxis_title="PCA Komponen 2")
    st.plotly_chart(fig_scatter, use_container_width=True, config={'displayModeBar': False})
    st.markdown('</div>', unsafe_allow_html=True)

# ─── CHART ROW 2: Karakteristik + Radar ─────────────────────────────────────────
col3, col4 = st.columns(2)

# Chart 3: Bar Karakteristik Cluster
with col3:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">📊 Karakteristik Tiap Cluster</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Rata-rata nilai G3, waktu belajar, dan absensi per cluster</div>', unsafe_allow_html=True)

    cluster_stats = result_df.groupby('cluster')[['G3','studytime','absences']].mean().reset_index()
    cluster_stats['label'] = cluster_stats['cluster'].apply(lambda c: CLUSTER_LABELS.get(c, f'Cluster {c}'))

    fig_bar = go.Figure()
    for metric, color, label_txt in [
        ('G3', '#10b981', 'Rata-rata G3'),
        ('studytime', '#6366f1', 'Waktu Belajar'),
        ('absences', '#ef4444', 'Absensi')
    ]:
        if metric in cluster_stats.columns:
            fig_bar.add_trace(go.Bar(
                name=label_txt,
                x=cluster_stats['label'],
                y=cluster_stats[metric],
                marker=dict(color=color, line=dict(width=0)),
                text=[f"{v:.1f}" for v in cluster_stats[metric]],
                textposition='outside',
                textfont=dict(size=11, color='#e2e8f0')
            ))

    fig_bar.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Inter', color='#94a3b8', size=12),
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(gridcolor='rgba(6,182,212,0.1)', zerolinecolor='rgba(6,182,212,0.1)', tickangle=-15),
        yaxis=dict(gridcolor='rgba(6,182,212,0.1)', zerolinecolor='rgba(6,182,212,0.1)', title="Nilai Rata-rata"),
        height=300,
        barmode='group',
        legend=dict(orientation='h', y=1.1, x=0, bgcolor='rgba(0,0,0,0)', font=dict(color='#94a3b8'))
    )
    st.plotly_chart(fig_bar, use_container_width=True, config={'displayModeBar': False})
    st.markdown('</div>', unsafe_allow_html=True)

# Chart 4: Radar Chart
with col4:
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">🕸️ Radar Chart Profil Cluster</div>', unsafe_allow_html=True)
    st.markdown('<div class="chart-subtitle">Perbandingan profil multi-dimensi tiap cluster</div>', unsafe_allow_html=True)

    radar_metrics = [m for m in ['G3', 'studytime', 'famrel', 'freetime', 'health'] if m in result_df.columns]
    radar_labels = {'G3': 'Nilai', 'studytime': 'Belajar', 'famrel': 'Keluarga', 'freetime': 'Waktu Bebas', 'health': 'Kesehatan'}

    fig_radar = go.Figure()
    for c in sorted(result_df['cluster'].unique()):
        sub = result_df[result_df['cluster'] == c]
        vals = [sub[m].mean() for m in radar_metrics]
        cats = [radar_labels.get(m, m) for m in radar_metrics]
        vals_closed = vals + [vals[0]]
        cats_closed = cats + [cats[0]]

        fig_radar.add_trace(go.Scatterpolar(
            r=vals_closed,
            theta=cats_closed,
            fill='toself',
            name=CLUSTER_LABELS.get(c, f'Cluster {c}'),
            line=dict(color=CLUSTER_COLORS.get(c, '#888'), width=2),
            fillcolor="rgba(16, 185, 129, 0.15)" if c == 0 else
                      "rgba(99, 102, 241, 0.15)" if c == 1 else
                      "rgba(239, 68, 68, 0.15)",
            opacity=0.85
        ))

    fig_radar.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        polar=dict(
            bgcolor='rgba(0,0,0,0)',
            radialaxis=dict(visible=True, gridcolor='rgba(6,182,212,0.15)', color='#475569'),
            angularaxis=dict(gridcolor='rgba(6,182,212,0.15)', color='#94a3b8')
        ),
        font=dict(family='Inter', color='#94a3b8'),
        margin=dict(l=20, r=20, t=30, b=20),
        height=300,
        showlegend=True,
        legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='#94a3b8', size=11))
    )
    st.plotly_chart(fig_radar, use_container_width=True, config={'displayModeBar': False})
    st.markdown('</div>', unsafe_allow_html=True)

# ─── CLUSTER SUMMARY CARDS ───────────────────────────────────────────────────────
st.markdown('<div class="section-divider"><div class="section-divider-line"></div><div class="section-divider-text">🗂️ Ringkasan Cluster</div><div class="section-divider-line" style="background:linear-gradient(90deg,transparent,rgba(6,182,212,0.4));"></div></div>', unsafe_allow_html=True)

c_cols = st.columns(3)
cluster_info = [
    (0, 'c0', '🏆', 'Siswa Berprestasi', '#10b981'),
    (1, 'c1', '📚', 'Siswa Rata-rata', '#6366f1'),
    (2, 'c2', '⚠️', 'Siswa Perlu Perhatian', '#ef4444'),
]

for col, (cid, css_cls, icon, name, color) in zip(c_cols, cluster_info):
    count = len(result_df[result_df['cluster'] == cid])
    desc = get_cluster_description(cid)
    avg_g3 = result_df[result_df['cluster'] == cid]['G3'].mean() if 'G3' in result_df.columns else 0
    with col:
        st.markdown(f"""
        <div class="cluster-card {css_cls}">
            <span class="cluster-icon">{icon}</span>
            <div class="cluster-name" style="color:#ffffff; font-weight:800; text-shadow: 0 2px 4px rgba(0,0,0,0.3);">{name}</div>
            <div class="cluster-desc">{desc}</div>
            <div style="margin-top:1rem; display:flex; gap:0.5rem; flex-wrap:wrap;">
                <span class="cluster-count">👥 {count} siswa</span>
                <span class="cluster-count">📊 Avg G3: {avg_g3:.1f}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ─── DATA TABLE ──────────────────────────────────────────────────────────────────
st.markdown('<div class="chart-card" style="margin-top:1.5rem;">', unsafe_allow_html=True)
st.markdown('<div class="chart-title">📋 Tabel Data Hasil Clustering</div>', unsafe_allow_html=True)
st.markdown('<div class="chart-subtitle">Detail setiap siswa beserta cluster yang ditentukan</div>', unsafe_allow_html=True)

display_df = result_df.copy()
display_df['Cluster Label'] = display_df['cluster'].apply(get_cluster_label)
display_df['Cluster'] = display_df['cluster']

show_cols = [c for c in ['Cluster', 'Cluster Label', 'G3', 'studytime', 'absences', 'failures', 'famrel', 'health'] if c in display_df.columns]

st.dataframe(
    display_df[show_cols].sort_values('Cluster').reset_index(drop=True),
    use_container_width=True,
    height=320
)
st.markdown('</div>', unsafe_allow_html=True)

# ─── FOOTER ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding: 2rem 0 1rem 0; color:#334155; font-size:0.8rem;">
    🔵 K-Means Clustering · Student Performance Analytics · Proyek Akhir Pengantar Sains Data · 2026
</div>
""", unsafe_allow_html=True)