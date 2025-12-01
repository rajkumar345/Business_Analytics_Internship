# task8_clustering_segmentation.py
import os
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("../outputs", exist_ok=True)

# 1. Load data
df = pd.read_csv(r"../Level_1_Beginner/data/Data_set 2.csv")

# 2. Select numeric preference columns (example)
pref_cols = ['Mutual_Funds','Equity_Market','Debentures','Government_Bonds','Fixed_Deposits','PPF','Gold']
pref_cols = [c for c in pref_cols if c in df.columns]
X = df[pref_cols].copy()

# 3. Impute & scale
imputer = SimpleImputer(strategy='median')
scaler = StandardScaler()
X_imp = imputer.fit_transform(X)
X_scaled = scaler.fit_transform(X_imp)

# 4. Choose k with elbow + silhouette
inertias = []
sil_scores = []
K_range = range(2,9)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_))

pd.DataFrame({'k':list(K_range), 'inertia':inertias, 'silhouette':sil_scores}).to_csv("../outputs/task8_k_evaluation.csv", index=False)

# 5. Plot elbow & silhouette
plt.figure(figsize=(6,3))
plt.plot(K_range, inertias, '-o')
plt.xlabel("k")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.tight_layout()
plt.savefig("../outputs/task8_elbow.png")
plt.close()

plt.figure(figsize=(6,3))
plt.plot(K_range, sil_scores, '-o')
plt.xlabel("k")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Scores")
plt.tight_layout()
plt.savefig("../outputs/task8_silhouette.png")
plt.close()

# 6. Choose k (pick best silhouette or elbow - here we pick k with max silhouette)
best_k = K_range[int(np.argmax(sil_scores))]
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)
df['cluster'] = clusters

# 7. Profile clusters
cluster_profile = df.groupby('cluster')[pref_cols].mean().round(3)
cluster_profile.to_csv("../outputs/task8_cluster_profile.csv")

# 8. PCA for 2D visualization
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
plt.figure(figsize=(7,5))
sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=clusters, palette='tab10', s=60)
plt.title(f"PCA plot (k={best_k})")
plt.tight_layout()
plt.savefig("../outputs/task8_pca_clusters.png")
plt.close()

# 9. Save df with cluster labels
df.to_csv("../outputs/task8_labeled_data.csv", index=False)

print(f"Task 8 complete. k={best_k}. Outputs saved to ../outputs/")
