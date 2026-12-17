import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import joblib
import os

KMEANS_PATH = os.path.join(os.path.dirname(__file__), 'kmeans_model.pkl')
CLUSTER_SCALER_PATH = os.path.join(os.path.dirname(__file__), 'cluster_scaler.pkl')

CLUSTER_FEATURES = [
    'G1', 'G2', 'G3', 'studytime', 'absences',
    'failures', 'famrel', 'freetime', 'goout', 'health'
]

def get_cluster_features(df: pd.DataFrame):
    available = [c for c in CLUSTER_FEATURES if c in df.columns]
    return df[available].dropna()

def compute_elbow(df: pd.DataFrame, max_k=10):
    X = get_cluster_features(df)
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)
    inertias = []
    k_range = range(2, max_k + 1)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_sc)
        inertias.append(km.inertia_)
    return list(k_range), inertias

def train_kmeans(df: pd.DataFrame, n_clusters=3):
    X = get_cluster_features(df)
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_sc)

    sil_score = silhouette_score(X_sc, labels)

    # PCA for visualization
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_sc)

    result_df = X.copy()
    result_df['cluster'] = labels
    result_df['PCA1'] = X_pca[:, 0]
    result_df['PCA2'] = X_pca[:, 1]
    result_df.index = X.index

    joblib.dump(kmeans, KMEANS_PATH)
    joblib.dump(scaler, CLUSTER_SCALER_PATH)

    return kmeans, result_df, sil_score

def load_kmeans():
    if os.path.exists(KMEANS_PATH) and os.path.exists(CLUSTER_SCALER_PATH):
        km = joblib.load(KMEANS_PATH)
        sc = joblib.load(CLUSTER_SCALER_PATH)
        return km, sc
    return None, None

def get_cluster_label(cluster_id: int) -> str:
    mapping = {
        0: "Siswa Berprestasi",
        1: "Siswa Rata-rata",
        2: "Siswa Perlu Perhatian"
    }
    return mapping.get(cluster_id, f"Cluster {cluster_id}")

def get_cluster_description(cluster_id: int) -> str:
    desc = {
        0: "Nilai tinggi, rajin belajar, absensi rendah. Siswa yang konsisten berprestasi dan memiliki motivasi belajar tinggi.",
        1: "Nilai cukup, waktu belajar sedang, absensi normal. Siswa yang berada di jalur rata-rata dan memiliki potensi untuk berkembang.",
        2: "Nilai rendah, kurang belajar, absensi tinggi. Siswa yang membutuhkan perhatian ekstra dan bimbingan dari guru maupun orang tua."
    }
    return desc.get(cluster_id, "Karakteristik tidak tersedia.")
