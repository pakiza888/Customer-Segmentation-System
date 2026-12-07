
import pandas as pd
import numpy as np

from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

from knn_recommendation import recommend_products


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("dataset/cleaned_retail.csv")

df = df[
    (df["CustomerID"].notna()) &
    (df["Quantity"] > 0) &
    (df["UnitPrice"] > 0)
].copy()

df["StockCode"] = df["StockCode"].astype(str)

# Keep unique customer-product purchases
purchases = df[
    ["CustomerID", "StockCode"]
].drop_duplicates()

print("Total customers:", purchases["CustomerID"].nunique())
print("Total products:", purchases["StockCode"].nunique())


# ==========================================
# 2. CREATE TRAINING AND TESTING DATA
# ==========================================

rng = np.random.default_rng(42)

train_pairs = []
test_products = {}

for customer_id, group in purchases.groupby("CustomerID"):

    products = group["StockCode"].unique()

    if len(products) < 2:
        continue

    # Hold out 20% of products
    test_count = max(1, round(len(products) * 0.20))
    test_count = min(test_count, len(products) - 1)

    held_out = rng.choice(
        products,
        size=test_count,
        replace=False
    )

    remaining = [
        product for product in products
        if product not in held_out
    ]

    test_products[customer_id] = set(held_out)

    for product in remaining:
        train_pairs.append((customer_id, product))


train_df = pd.DataFrame(
    train_pairs,
    columns=["CustomerID", "StockCode"]
)

print("\nTraining purchases:", len(train_df))
print("Customers prepared for testing:", len(test_products))


# ==========================================
# 3. CREATE TRAINING MATRIX
# ==========================================

customer_ids = sorted(
    train_df["CustomerID"].unique()
)

product_codes = sorted(
    train_df["StockCode"].unique()
)

customer_map = {
    customer: index
    for index, customer in enumerate(customer_ids)
}

product_map = {
    product: index
    for index, product in enumerate(product_codes)
}

rows = train_df["CustomerID"].map(customer_map)
cols = train_df["StockCode"].map(product_map)

matrix = csr_matrix(
    (
        np.ones(len(train_df)),
        (rows, cols)
    ),
    shape=(len(customer_ids), len(product_codes))
)


# ==========================================
# 4. TRAIN KNN MODEL
# ==========================================

knn_model = NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_neighbors=6
)

knn_model.fit(matrix)

# Product descriptions
product_info = (
    df.groupby("StockCode")["Description"]
    .first()
    .reindex(product_codes)
    .fillna("Unknown Product")
)

model_data = {
    "model": knn_model,
    "matrix": matrix,
    "customer_ids": customer_ids,
    "product_codes": product_codes,
    "product_info": product_info
}

print("\nEvaluation KNN model trained!")


# ==========================================
# 5. PREPARE EVALUATION CUSTOMERS
# ==========================================

available_products = set(product_codes)

evaluation_data = {}

for customer_id, held_out in test_products.items():

    relevant_products = held_out.intersection(
        available_products
    )

    if relevant_products and customer_id in customer_map:
        evaluation_data[customer_id] = relevant_products

print(
    "Customers included in evaluation:",
    len(evaluation_data)
)


# ==========================================
# 6. EVALUATE KNN SETTINGS
# ==========================================

def evaluate_knn(n_neighbors, top_k=5):

    precision_scores = []
    recall_scores = []

    for customer_id, actual_products in evaluation_data.items():

        similar, recommendations = recommend_products(
            model_data,
            customer_id=customer_id,
            n_neighbors=n_neighbors,
            top_n=top_k
        )

        # Handle empty recommendations
        if (
            recommendations is None
            or recommendations.empty
            or "ProductCode" not in recommendations.columns
        ):
            recommended_products = set()

        else:
            recommended_products = set(
                recommendations["ProductCode"].astype(str)
            )

        # Convert actual products to strings
        actual_products = set(
            str(product) for product in actual_products
        )

        # Find relevant recommendations
        hits = len(
            recommended_products.intersection(actual_products)
        )

        # Precision@5
        precision = hits / top_k

        # Recall@5
        recall = hits / len(actual_products)

        precision_scores.append(precision)
        recall_scores.append(recall)

    return (
        np.mean(precision_scores),
        np.mean(recall_scores)
    )


# ==========================================
# 7. COMPARE 3 AND 5 NEIGHBORS
# ==========================================

print("\n===== KNN EVALUATION RESULTS =====")

results = []

for neighbors in [3, 5]:

    precision, recall = evaluate_knn(
        n_neighbors=neighbors,
        top_k=5
    )

    results.append({
        "Neighbors": neighbors,
        "Precision@5": round(precision, 4),
        "Recall@5": round(recall, 4)
    })

    print("\nNeighbors:", neighbors)
    print("Precision@5:", round(precision, 4))
    print("Recall@5:", round(recall, 4))


# ==========================================
# 8. SAVE EVALUATION RESULTS
# ==========================================

results_df = pd.DataFrame(results)


results_df.to_csv(
    "dataset/knn_evaluation_results.csv",
    index=False
)

print("\n===== FINAL COMPARISON =====")
print(results_df.to_string(index=False))

print("\nEvaluation results saved successfully!")
