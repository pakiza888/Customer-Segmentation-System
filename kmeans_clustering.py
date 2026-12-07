
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 1. Load RFM dataset
rfm = pd.read_csv(
    "dataset/rfm_scored.csv",
    index_col="CustomerID"
)

print("Original RFM Shape:", rfm.shape)

# 2. Select RFM features
features = ["Recency", "Frequency", "Monetary"]

X = rfm[features].copy()

# 3. Apply log transformation
X = np.log1p(X)

# 4. Scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nFeature scaling completed!")

# 5. Elbow Method and Silhouette Score
inertia_values = []
silhouette_values = []
k_values = range(2, 9)

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    inertia_values.append(model.inertia_)

    score = silhouette_score(X_scaled, labels)
    silhouette_values.append(score)

    print(
        f"K = {k}, "
        f"Inertia = {model.inertia_:.2f}, "
        f"Silhouette Score = {score:.4f}"
    )

# 6. Create plots folder
os.makedirs("plots", exist_ok=True)

# 7. Elbow Method plot
plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    inertia_values,
    marker="o"
)

plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.grid(True)

plt.savefig("plots/elbow_method.png", dpi=300)
plt.show()

# 8. Silhouette Score plot
plt.figure(figsize=(8, 5))

plt.plot(
    list(k_values),
    silhouette_values,
    marker="o"
)

plt.title("Silhouette Score Analysis")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(k_values))
plt.grid(True)

plt.savefig("plots/silhouette_score.png", dpi=300)
plt.show()

# 9. Select K with the highest silhouette score
best_k = list(k_values)[
    np.argmax(silhouette_values)
]

print("\nBest Number of Clusters:", best_k)

# 10. Train final K-Means model
final_model = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

rfm["Cluster"] = final_model.fit_predict(X_scaled)

# 11. Display cluster counts
print("\n===== CLUSTER DISTRIBUTION =====")
print(rfm["Cluster"].value_counts().sort_index())

# 12. Cluster summary
cluster_summary = rfm.groupby("Cluster")[features].mean()

print("\n===== CLUSTER SUMMARY =====")
print(cluster_summary)

# 13. Save results
rfm.to_csv("dataset/kmeans_customers.csv")

cluster_summary.to_csv(
    "dataset/cluster_summary.csv"
)

print("\nK-MEANS CLUSTERING COMPLETED!")
print("Total Customers:", len(rfm))
print("Number of Clusters:", best_k)
print("Saved: dataset/kmeans_customers.csv")
print("Saved: dataset/cluster_summary.csv")
print("Plots saved in plots folder.")
