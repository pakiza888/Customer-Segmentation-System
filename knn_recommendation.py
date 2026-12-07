
import pandas as pd
import numpy as np
import joblib

from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


# ==========================================
# 1. LOAD CLEANED DATASET
# ==========================================

def build_recommendation_model():

    df = pd.read_csv("dataset/cleaned_retail.csv")

    # Keep valid customer purchases
    df = df[
        (df["CustomerID"].notna()) &
        (df["Quantity"] > 0) &
        (df["UnitPrice"] > 0)
    ].copy()

    # Convert product codes to strings
    df["StockCode"] = df["StockCode"].astype(str)

    print("Dataset loaded successfully!")
    print("Transactions:", len(df))


    # ==========================================
    # 2. CREATE CUSTOMER-PRODUCT MATRIX
    # ==========================================

    # One row per customer-product combination
    purchases = df[
        ["CustomerID", "StockCode"]
    ].drop_duplicates()

    customer_ids = sorted(df["CustomerID"].unique())

    product_codes = sorted(df["StockCode"].unique())

    customer_map = {
        customer: index
        for index, customer in enumerate(customer_ids)
    }

    product_map = {
        product: index
        for index, product in enumerate(product_codes)
    }

    rows = purchases["CustomerID"].map(customer_map)
    cols = purchases["StockCode"].map(product_map)

    # Create a sparse binary purchase matrix
    purchase_matrix = csr_matrix(
        (
            np.ones(len(purchases)),
            (rows, cols)
        ),
        shape=(len(customer_ids), len(product_codes))
    )

    print("Customer-product matrix created!")
    print("Customers:", len(customer_ids))
    print("Products:", len(product_codes))


    # ==========================================
    # 3. TRAIN KNN MODEL
    # ==========================================

    knn_model = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_neighbors=6
    )

    knn_model.fit(purchase_matrix)

    print("KNN model trained successfully!")


    # ==========================================
    # 4. SAVE PRODUCT INFORMATION
    # ==========================================

    product_info = (
        df.groupby("StockCode")["Description"]
        .first()
        .reindex(product_codes)
        .fillna("Unknown Product")
    )

    # Store everything needed for recommendations
    model_data = {
        "model": knn_model,
        "matrix": purchase_matrix,
        "customer_ids": customer_ids,
        "product_codes": product_codes,
        "product_info": product_info
    }

    joblib.dump(
        model_data,
        "dataset/knn_recommendation_model.joblib"
    )

    return model_data


# ==========================================
# 5. RECOMMEND PRODUCTS
# ==========================================

def recommend_products(
    model_data,
    customer_id,
    n_neighbors=5,
    top_n=5
):

    model = model_data["model"]
    matrix = model_data["matrix"]
    customer_ids = model_data["customer_ids"]
    product_codes = model_data["product_codes"]
    product_info = model_data["product_info"]

    # Check customer availability
    if customer_id not in customer_ids:
        print("Customer ID not found!")
        return None, None

    customer_index = customer_ids.index(customer_id)

    # Find similar customers
    distances, indices = model.kneighbors(
        matrix[customer_index],
        n_neighbors=n_neighbors + 1
    )

    similar_customers = []

    # Store product recommendation scores
    scores = np.zeros(len(product_codes))
    support = np.zeros(len(product_codes))

    for neighbor_index, distance in zip(
        indices[0], distances[0]
    ):

        # Exclude the selected customer
        if neighbor_index == customer_index:
            continue

        similarity = 1 - distance

        similar_customer_id = customer_ids[neighbor_index]

        similar_customers.append({
            "CustomerID": similar_customer_id,
            "Similarity": round(similarity, 4)
        })

        # Products purchased by this similar customer
        purchased_products = matrix.getrow(
            neighbor_index
        ).indices

        for product_index in purchased_products:

            scores[product_index] += similarity
            support[product_index] += 1

    # Products already purchased by selected customer
    existing_products = set(
        matrix.getrow(customer_index).indices
    )

    # Remove already purchased products
    for product_index in existing_products:
        scores[product_index] = 0

    # Get highest recommendation scores
    recommended_indices = np.argsort(scores)[::-1]

    recommendations = []

    for product_index in recommended_indices:

        if scores[product_index] <= 0:
            continue

        recommendations.append({
            "ProductCode": product_codes[product_index],
            "Product": product_info.iloc[product_index],
            "SimilarityScore": round(
                scores[product_index], 4
            ),
            "RecommendedByCustomers": int(
                support[product_index]
            )
        })

        if len(recommendations) == top_n:
            break

    similar_df = pd.DataFrame(similar_customers)

    recommendations_df = pd.DataFrame(recommendations)

    return similar_df, recommendations_df


# ==========================================
# 6. TEST THE RECOMMENDATION SYSTEM
# ==========================================

if __name__ == "__main__":

    model_data = build_recommendation_model()

    print("\n===== CUSTOMER RECOMMENDATION TEST =====")

    # Select an existing customer
    test_customer = 17850.0

    similar, recommendations = recommend_products(
        model_data,
        customer_id=test_customer,
        n_neighbors=5,
        top_n=5
    )

    print("\nSelected Customer:", test_customer)

    print("\n===== SIMILAR CUSTOMERS =====")

    print(similar.to_string(index=False))

    print("\n===== RECOMMENDED PRODUCTS =====")

    if recommendations.empty:
        print("No new product recommendations found.")
    else:
        print(recommendations.to_string(index=False))
