# 🚖 Proyecto de Clustering de Transporte – Rama `Feature_Proyecto4`

**Autores:**  
- 👨‍💻 **Joan Stiven Castañeda Vivas** – Desarrollo del código, integración de algoritmos y generación del reporte.  
- 👩‍💻 **Fabian Esteban Osorio Torres** – Análisis, documentación y presentación de resultados.

---

## 🧠 Descripción general

Este proyecto, desarrollado en la rama **`Feature_Proyecto4`**, aplica **técnicas de aprendizaje no supervisado (clustering)** para analizar datos de transporte y descubrir patrones ocultos entre viajes.

Se exploran tres enfoques de agrupamiento:
- **K-Means**
- **DBSCAN**
- **Clustering Jerárquico (Agglomerative)**

Además, se utiliza **PCA (Análisis de Componentes Principales)** para reducir dimensiones y visualizar la separación entre grupos.  
Al final, se genera un **reporte HTML automático** con métricas, gráficos y conclusiones.

---

## 🎯 Objetivos del proyecto

1. Preparar y normalizar un dataset de transporte con variables cuantitativas y cualitativas.  
2. Aplicar y comparar distintos algoritmos de clustering.  
3. Visualizar los resultados mediante gráficos 2D (PCA).  
4. Exportar los resultados y conclusiones en un **reporte `report.html`** dentro de la carpeta de salida.

---

## 🧩 Tecnologías y librerías

| Tecnología | Descripción |
|-------------|--------------|
| **Python 3.10+** | Lenguaje de desarrollo |
| **pandas / numpy** | Limpieza y análisis de datos |
| **matplotlib / seaborn** | Visualización de resultados |
| **scikit-learn** | Modelos de clustering y métricas |
| **StandardScaler / PCA** | Normalización y reducción de dimensionalidad |
| **os / datetime** | Manejo de archivos y reporte automático |

---

## ⚙️ Pasos para ejecución

### 1️⃣ Cambiar a la rama del proyecto
```bash
git checkout Feature_Proyecto4

2️⃣ Instalar dependencias
pip install pandas numpy matplotlib seaborn scikit-learn

3️⃣ Ejecutar el script principal
python Activi4.py

4️⃣ Revisar resultados
Los resultados se generan automáticamente en la carpeta salida_clustering/, que incluye:

Imágenes (.png)

Centroides (kmeans_centroids.csv)

Dataset con clusters (dataset_con_clusters.csv)

Reporte final (report.html)

📁 Estructura del proyecto
📦 Feature_Proyecto4/
 ┣ 📜 clustering_transporte.py
 ┣ 📜 dataset_transporte.csv
 ┣ 📁 salida_clustering/
 ┃ ┣ 📜 dataset_con_clusters.csv
 ┃ ┣ 📜 kmeans_centroids.csv
 ┃ ┣ 📊 elbow_kmeans.png
 ┃ ┣ 📊 kmeans_k3_pca.png
 ┃ ┣ 📊 dbscan_pca.png
 ┃ ┣ 📊 agglo_pca.png
 ┃ ┗ 🧾 report.html
 ┗ 📜 README.md

📊 Resultados principales
K-Means (k=3): agrupó los viajes en tres segmentos bien diferenciados, con un silhouette score elevado.

DBSCAN: permitió detectar viajes atípicos o anómalos (ruido).

Clustering jerárquico: confirmó la separación natural de los grupos detectados.

El reporte HTML muestra comparaciones visuales y estadísticas detalladas.

🧾 Reporte generado
El archivo report.html contiene:

📊 Gráficos de PCA y comparativas entre algoritmos.

📈 Tablas de centroides.

🧮 Métricas de desempeño.

🧭 Ejemplos representativos por cluster.

🕓 Fecha y hora de ejecución del análisis.

