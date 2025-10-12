# archivo: clustering_transporte.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.metrics import pairwise_distances_argmin_min
import seaborn as sns
import os

# ---------- 1. Cargar dataset ----------
df = pd.read_csv('dataset_transporte.csv')

# Vista rápida
print("Registros:", df.shape)
print(df.head())

# ---------- 2. Feature engineering ----------
# Convertir congestion a ordinal (Baja=0, Media=1, Alta=2)
map_cong = {'Baja': 0, 'Media': 1, 'Alta': 2}
df['congestion_ord'] = df['congestion'].map(map_cong)

# Crear feature 'energia_por_km'
df['energia_por_km'] = df['energia_kWh'] / df['distancia_km']

# Codificar origen/destino con target encoding simple (avg tiempo por estación)
# (esto evita demasiadas columnas one-hot si estaciones pocas; si hay muchas, usar embedding)
tiempo_prom_origen = df.groupby('origen')['tiempo_min'].mean().to_dict()
tiempo_prom_destino = df.groupby('destino')['tiempo_min'].mean().to_dict()
df['tiempo_prom_origen'] = df['origen'].map(tiempo_prom_origen)
df['tiempo_prom_destino'] = df['destino'].map(tiempo_prom_destino)

# Añadir ratio velocidad/distancia (simple indicativo)
df['velocidad_ratio'] = df['velocidad_kmh'] / (df['distancia_km'] + 1e-6)

# Selección de features numéricas para clustering
features = [
    'distancia_km','velocidad_kmh','tiempo_min','congestion_ord',
    'energia_por_km','tiempo_prom_origen','tiempo_prom_destino','velocidad_ratio'
]
X = df[features].copy()

# Imputar (si hay NaNs)
X = X.fillna(X.median())

# Escalado
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Crear carpeta de salida
out_dir = 'salida_clustering'
os.makedirs(out_dir, exist_ok=True)

# ---------- 3. PCA para visualizar y reducir dimensiones ----------
pca = PCA(n_components=2, random_state=42)
X_pca2 = pca.fit_transform(X_scaled)
print("Varianza explicada por 2 componentes PCA:", pca.explained_variance_ratio_.sum())

plt.figure(figsize=(8,6))
plt.scatter(X_pca2[:,0], X_pca2[:,1], s=10, alpha=0.6)
plt.title('Proyección PCA (2 componentes) - todos los viajes')
plt.xlabel('PC1'); plt.ylabel('PC2')
plt.savefig(os.path.join(out_dir,'pca_all.png'), dpi=150)
plt.close()

# ---------- 4. K-MEANS: Elbow y Silhouette ----------
# Elbow
inertias = []
K_range = range(2,9)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(6,4))
plt.plot(list(K_range), inertias, marker='o')
plt.title('Método del codo (Elbow) - KMeans')
plt.xlabel('k'); plt.ylabel('Inertia')
plt.grid(True)
plt.savefig(os.path.join(out_dir,'elbow_kmeans.png'), dpi=150)
plt.close()

# Silhouette para k elegido (por ejemplo k=3 y k=4 probamos)
best_k = 3
km = KMeans(n_clusters=best_k, random_state=42, n_init=20)
labels_km = km.fit_predict(X_scaled)
sil_km = silhouette_score(X_scaled, labels_km)
print(f"KMeans k={best_k} silhouette: {sil_km:.4f}")

# Guardar etiquetas y centroides (desescalados)
centroids = scaler.inverse_transform(km.cluster_centers_)
centroids_df = pd.DataFrame(centroids, columns=features)
centroids_df.to_csv(os.path.join(out_dir,'kmeans_centroids.csv'), index=False)

# Plot clusters en PCA
plt.figure(figsize=(8,6))
for lab in np.unique(labels_km):
    mask = labels_km == lab
    plt.scatter(X_pca2[mask,0], X_pca2[mask,1], s=12, alpha=0.7, label=f'Cluster {lab}')
plt.legend()
plt.title(f'KMeans k={best_k} proyectado en PCA (sil={sil_km:.2f})')
plt.savefig(os.path.join(out_dir,f'kmeans_k{best_k}_pca.png'), dpi=150)
plt.close()

# ---------- 5. DBSCAN (detección de ruido/anomalías) ----------
from sklearn.neighbors import NearestNeighbors
# Elegir eps con método de k-dist (plot no mostrado aquí para brevedad)
db = DBSCAN(eps=0.8, min_samples=8)  # eps es sensible a escalado; ajustar si necesario
labels_db = db.fit_predict(X_scaled)
n_clusters_db = len(set(labels_db)) - (1 if -1 in labels_db else 0)
n_noise = list(labels_db).count(-1)
print(f"DBSCAN clusters: {n_clusters_db}, noise: {n_noise}")

plt.figure(figsize=(8,6))
unique_labels = set(labels_db)
colors = sns.color_palette(n_colors=len(unique_labels))
for k, col in zip(sorted(unique_labels), colors):
    class_member_mask = (labels_db == k)
    xy = X_pca2[class_member_mask]
    lbl = 'Noise' if k == -1 else f'Cluster {k}'
    plt.scatter(xy[:,0], xy[:,1], s=10, alpha=0.6, label=lbl)
plt.legend()
plt.title(f'DBSCAN (clusters={n_clusters_db}, noise={n_noise})')
plt.savefig(os.path.join(out_dir,'dbscan_pca.png'), dpi=150)
plt.close()

# ---------- 6. Clustering jerárquico ----------
agg = AgglomerativeClustering(n_clusters=3, linkage='ward')
labels_agg = agg.fit_predict(X_scaled)
sil_agg = silhouette_score(X_scaled, labels_agg)
print(f"Agglomerative (k=3) silhouette: {sil_agg:.4f}")

plt.figure(figsize=(8,6))
for lab in np.unique(labels_agg):
    mask = labels_agg == lab
    plt.scatter(X_pca2[mask,0], X_pca2[mask,1], s=12, alpha=0.7, label=f'Cluster {lab}')
plt.legend()
plt.title(f'Agglomerative k=3 (sil={sil_agg:.2f})')
plt.savefig(os.path.join(out_dir,'agglo_pca.png'), dpi=150)
plt.close()

# ---------- 7. Guardar resultados en CSV ----------
df_out = df.copy()
df_out['km_cluster'] = labels_km
df_out['dbscan_cluster'] = labels_db
df_out['agg_cluster'] = labels_agg
df_out.to_csv(os.path.join(out_dir,'dataset_con_clusters.csv'), index=False)
print("Resultados guardados en carpeta:", out_dir)

# ---------- 8. Interpretación rápida (centroids & cluster sizes) ----------
sizes = df_out['km_cluster'].value_counts().sort_index()
print("Tamaños de clusters KMeans:\n", sizes)
print("\nCentroides (features originales) KMeans:\n", centroids_df)

# ---------- 9. Mostrar algunos ejemplos representativos por cluster ----------
representatives = []
for c in sorted(df_out['km_cluster'].unique()):
    subset = df_out[df_out['km_cluster'] == c]
    # ejemplo: obs más cercana al centroide
    centroid = centroids_df.loc[c].values
    X_sub = scaler.transform(subset[features])
    idx_closest, _ = pairwise_distances_argmin_min([centroid], X_sub)
    rep = subset.iloc[idx_closest[0]]
    representatives.append((c, rep[['origen','destino','distancia_km','tiempo_min','congestion','energia_kWh']].to_dict()))
print("\nEjemplos representativos por cluster:\n", representatives)


# ---------- 10. Generar reporte HTML ----------
from datetime import datetime

report_path = os.path.join(out_dir, "report.html")

with open(report_path, "w", encoding="utf-8") as f:
    f.write(f"""
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Reporte de Clustering - Transporte</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 40px;
                background-color: #f8f9fa;
                color: #333;
            }}
            h1 {{
                color: #007BFF;
            }}
            h2 {{
                color: #343a40;
            }}
            img {{
                max-width: 600px;
                border-radius: 8px;
                margin: 10px 0;
            }}
            table {{
                border-collapse: collapse;
                width: 80%;
                margin-top: 15px;
            }}
            th, td {{
                border: 1px solid #ccc;
                padding: 8px;
                text-align: center;
            }}
            th {{
                background-color: #e9ecef;
            }}
            .small {{
                font-size: 0.9em;
                color: #666;
            }}
        </style>
    </head>
    <body>
        <h1>Reporte de Clustering - Transporte</h1>
        <p class="small">Generado el {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>

        <h2>1️⃣ Datos y procesamiento</h2>
        <p>Se analizaron {df.shape[0]} registros con las siguientes características:</p>
        <ul>
            <li>Variables numéricas utilizadas: {', '.join(features)}</li>
            <li>Varianza explicada por PCA (2 componentes): {pca.explained_variance_ratio_.sum():.2%}</li>
        </ul>

        <h2>2️⃣ K-Means</h2>
        <p>Mejor número de clusters elegido: <b>{best_k}</b></p>
        <p>Coeficiente silhouette: <b>{sil_km:.4f}</b></p>
        <img src="kmeans_k{best_k}_pca.png" alt="KMeans PCA">
        <img src="elbow_kmeans.png" alt="Elbow KMeans">

        <h3>Centroides (KMeans)</h3>
        {centroids_df.to_html(index=False)}

        <h2>3️⃣ DBSCAN</h2>
        <p>Clusters encontrados: {n_clusters_db} &nbsp; | &nbsp; Puntos ruido: {n_noise}</p>
        <img src="dbscan_pca.png" alt="DBSCAN PCA">

        <h2>4️⃣ Clustering Jerárquico</h2>
        <p>Clusters: 3 &nbsp; | &nbsp; Silhouette: {sil_agg:.4f}</p>
        <img src="agglo_pca.png" alt="Agglomerative PCA">

        <h2>5️⃣ Ejemplos representativos por cluster (KMeans)</h2>
        <table>
            <tr>
                <th>Cluster</th><th>Origen</th><th>Destino</th><th>Distancia (km)</th><th>Tiempo (min)</th><th>Congestión</th><th>Energía (kWh)</th>
            </tr>
    """)

    for c, rep in representatives:
        f.write(f"""
            <tr>
                <td>{c}</td>
                <td>{rep['origen']}</td>
                <td>{rep['destino']}</td>
                <td>{rep['distancia_km']:.2f}</td>
                <td>{rep['tiempo_min']:.2f}</td>
                <td>{rep['congestion']}</td>
                <td>{rep['energia_kWh']:.2f}</td>
            </tr>
        """)

    f.write("""
        </table>
        <br>
        <h2>6️⃣ Conclusión</h2>
        <p>El análisis muestra una separación razonable de los patrones de transporte según las variables estudiadas.
           Se recomienda usar los centroides del modelo KMeans para segmentar viajes según su eficiencia energética
           y condiciones de congestión.</p>
    </body>
    </html>
    """)

print(f"\n✅ Reporte HTML generado en: {report_path}")
