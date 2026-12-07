
import pandas as pd
import matplotlib.pyplot as plt
import os

# 1. Load K-Means results
rfm = pd.read_csv("dataset/kmeans_customers.csv")

# 2. Assign meaningful cluster names
cluster_names = {
    0: "Low-Engagement Customers",
    1: "High-Value Active Customers"
}

rfm["Customer_Type"] = rfm["Cluster"].map(cluster_names)

# 3. Create folders
os.makedirs("plots", exist_ok=True)

# 4. Customer distribution
cluster_counts = rfm["Customer_Type"].value_counts()

plt.figure(figsize=(8, 5))
cluster_counts.plot(kind="bar")

plt.title("Customer Cluster Distribution")
plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")
plt.xticks(rotation=15)
plt.grid(axis="y")

plt.tight_layout()
plt.savefig("plots/cluster_distribution.png", dpi=300)
plt.show()

# 5. Recency vs Monetary
plt.figure(figsize=(8, 5))

for cluster in sorted(rfm["Cluster"].unique()):
    data = rfm[rfm["Cluster"] == cluster]

    plt.scatter(
        data["Recency"],
        data["Monetary"],
        label=cluster_names[cluster],
        alpha=0.5
    )

plt.title("Customer Clusters: Recency vs Monetary")
plt.xlabel("Recency (Days)")
plt.ylabel("Monetary Value")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("plots/recency_monetary_clusters.png", dpi=300)
plt.show()

# 6. Frequency vs Monetary
plt.figure(figsize=(8, 5))

for cluster in sorted(rfm["Cluster"].unique()):
    data = rfm[rfm["Cluster"] == cluster]

    plt.scatter(
        data["Frequency"],
        data["Monetary"],
        label=cluster_names[cluster],
        alpha=0.5
    )

plt.title("Customer Clusters: Frequency vs Monetary")
plt.xlabel("Purchase Frequency")
plt.ylabel("Monetary Value")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("plots/frequency_monetary_clusters.png", dpi=300)
plt.show()

# 7. Cluster summary
summary = rfm.groupby("Customer_Type")[
    ["Recency", "Frequency", "Monetary"]
].mean()

print("\n===== FINAL CUSTOMER CLUSTER SUMMARY =====")
print(summary)

# 8. Save final results
rfm.to_csv("dataset/final_customer_segments.csv", index=False)

summary.to_csv("dataset/final_cluster_summary.csv")

print("\nSTEP 7 COMPLETED!")
print("Saved: dataset/final_customer_segments.csv")
print("Saved: dataset/final_cluster_summary.csv")
print("All visualizations saved in plots folder.")
