
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from knn_recommendation import recommend_products


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Segmentation System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #F8FAFC;
    color: #123B4A;
}

[data-testid="stSidebar"] {
    background-color: #123B4A;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

h1, h2, h3 {
    color: #123B4A;
}

[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #D5E7E5;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #0F766E;
}

.stButton > button {
    background-color: #0F766E;
    color: white;
    border-radius: 8px;
    border: none;
}

.stButton > button:hover {
    background-color: #115E59;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD CUSTOMER DATA
# ==========================================

@st.cache_data
def load_data():

    rfm = pd.read_csv("dataset/rfm_scored.csv")

    df = pd.read_csv(
        "dataset/final_customer_segments.csv"
    )

    # Remove unnecessary index columns

    rfm = rfm.loc[
        :, ~rfm.columns.str.startswith("Unnamed")
    ]

    df = df.loc[
        :, ~df.columns.str.startswith("Unnamed")
    ]

    # Recover CustomerID if saved as index

    if "CustomerID" not in df.columns:

        df = df.rename(
            columns={df.columns[0]: "CustomerID"}
        )

    if "CustomerID" not in rfm.columns:

        rfm = rfm.rename(
            columns={rfm.columns[0]: "CustomerID"}
        )

    # Add RFM segment if missing

    if "Segment" not in df.columns:

        df = df.merge(
            rfm[["CustomerID", "Segment"]],
            on="CustomerID",
            how="left"
        )

    return df


try:

    df = load_data()

except Exception as e:

    st.error("Unable to load customer datasets.")
    st.code(str(e))
    st.stop()


# ==========================================
# 4. LOAD KNN RECOMMENDATION MODEL
# ==========================================

@st.cache_resource
def load_recommendation_model():

    model_data = joblib.load(
        "dataset/knn_recommendation_model.joblib"
    )

    return model_data


# ==========================================
# 5. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("📊 Customer Insights")

st.sidebar.caption(
    "Customer Segmentation System"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard Overview",
        "RFM Analysis",
        "K-Means Analysis",
        "Customer Explorer",
        "Product Recommendations"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Machine Learning Based Customer Analysis"
)


# ==========================================
# 6. DASHBOARD HEADER
# ==========================================

st.markdown(
    '<div class="main-title">'
    'Customer Segmentation Dashboard'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Understand customer behavior using RFM Analysis '
    'and K-Means Clustering.'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# ==========================================
# 7. DASHBOARD OVERVIEW
# ==========================================

if page == "Dashboard Overview":

    st.subheader("Business Overview")

    total_customers = len(df)

    total_segments = (
        df["Segment"].nunique()
        if "Segment" in df.columns else 0
    )

    total_clusters = (
        df["Cluster"].nunique()
        if "Cluster" in df.columns else 0
    )

    total_revenue = (
        df["Monetary"].sum()
        if "Monetary" in df.columns else 0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "RFM Segments",
        total_segments
    )

    col3.metric(
        "K-Means Clusters",
        total_clusters
    )

    col4.metric(
        "Total Customer Monetary Value",
        f"{total_revenue:,.2f}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("RFM Segment Distribution")

        if "Segment" in df.columns:

            counts = df["Segment"].value_counts()

            fig, ax = plt.subplots(figsize=(8, 5))

            counts.plot(
                kind="bar",
                ax=ax
            )

            ax.set_xlabel("Customer Segment")
            ax.set_ylabel("Number of Customers")
            ax.tick_params(axis="x", rotation=35)
            ax.grid(axis="y", alpha=0.3)

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with right:

        st.subheader("K-Means Distribution")

        if "Customer_Type" in df.columns:

            counts = df["Customer_Type"].value_counts()

            fig, ax = plt.subplots(figsize=(8, 5))

            counts.plot(
                kind="pie",
                autopct="%1.1f%%",
                ax=ax,
                startangle=90
            )

            ax.set_ylabel("")

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.subheader("Business Insights")

    if "Customer_Type" in df.columns:

        low_count = (
            df["Customer_Type"] ==
            "Low-Engagement Customers"
        ).sum()

        high_count = (
            df["Customer_Type"] ==
            "High-Value Active Customers"
        ).sum()

        col1, col2 = st.columns(2)

        col1.info(
            f"{low_count:,} customers belong to "
            "the Low-Engagement group. "
            "Consider customer re-engagement campaigns."
        )

        col2.success(
            f"{high_count:,} customers belong to "
            "the High-Value Active group. "
            "Consider loyalty and retention campaigns."
        )


# ==========================================
# 8. RFM ANALYSIS
# ==========================================

elif page == "RFM Analysis":

    st.subheader("RFM Customer Segmentation")

    if "Segment" in df.columns:

        segment_counts = df["Segment"].value_counts()

        col1, col2 = st.columns(2)

        with col1:

            st.write("Customer Distribution")

            fig, ax = plt.subplots(figsize=(8, 6))

            segment_counts.plot(
                kind="pie",
                autopct="%1.1f%%",
                startangle=90,
                ax=ax
            )

            ax.set_ylabel("")

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with col2:

            st.write("Customer Counts")

            st.dataframe(
                segment_counts.rename("Customers"),
                use_container_width=True
            )

    st.divider()

    st.subheader("Average RFM Metrics")

    metrics = [
        "Recency",
        "Frequency",
        "Monetary"
    ]

    if all(col in df.columns for col in metrics):

        summary = df[metrics].mean()

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Average Recency",
            f"{summary['Recency']:.2f} days"
        )

        c2.metric(
            "Average Frequency",
            f"{summary['Frequency']:.2f}"
        )

        c3.metric(
            "Average Monetary",
            f"{summary['Monetary']:,.2f}"
        )

        st.bar_chart(summary)


# ==========================================
# 9. K-MEANS ANALYSIS
# ==========================================

elif page == "K-Means Analysis":

    st.subheader("K-Means Customer Clustering")

    if "Customer_Type" in df.columns:

        cluster_counts = df["Customer_Type"].value_counts()

        st.write("Cluster Distribution")

        st.bar_chart(cluster_counts)

        st.divider()

        st.subheader("Customer Behavior Visualization")

        if all(
            col in df.columns
            for col in ["Recency", "Monetary"]
        ):

            st.write("Recency vs Monetary")

            st.scatter_chart(
                df,
                x="Recency",
                y="Monetary",
                color="Customer_Type"
            )

        if all(
            col in df.columns
            for col in ["Frequency", "Monetary"]
        ):

            st.write("Frequency vs Monetary")

            st.scatter_chart(
                df,
                x="Frequency",
                y="Monetary",
                color="Customer_Type"
            )

        st.divider()

        st.subheader("Average Cluster Performance")

        summary = df.groupby("Customer_Type")[
            ["Recency", "Frequency", "Monetary"]
        ].mean()

        st.dataframe(
            summary,
            use_container_width=True
        )


# ==========================================
# 10. CUSTOMER EXPLORER
# ==========================================

elif page == "Customer Explorer":

    st.subheader("Customer Records and Search")

    filtered_df = df.copy()

    if "CustomerID" in filtered_df.columns:

        customer_id = st.text_input(
            "Search Customer ID"
        )

        if customer_id.strip():

            filtered_df = filtered_df[
                filtered_df["CustomerID"].astype(str)
                .str.contains(
                    customer_id.strip(),
                    case=False,
                    na=False
                )
            ]

    if "Segment" in df.columns:

        segments = sorted(
            df["Segment"].dropna().unique().tolist()
        )

        selected_segment = st.selectbox(
            "Filter by RFM Segment",
            ["All"] + segments
        )

        if selected_segment != "All":

            filtered_df = filtered_df[
                filtered_df["Segment"] == selected_segment
            ]

    if "Customer_Type" in df.columns:

        types = sorted(
            df["Customer_Type"].dropna().unique().tolist()
        )

        selected_cluster = st.selectbox(
            "Filter by K-Means Cluster",
            ["All"] + types
        )

        if selected_cluster != "All":

            filtered_df = filtered_df[
                filtered_df["Customer_Type"] ==
                selected_cluster
            ]

    st.write(
        f"Matching customers: {len(filtered_df):,}"
    )

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    csv = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Customer Records",
        data=csv,
        file_name="customer_segments.csv",
        mime="text/csv"
    )


# ==========================================
# 11. PRODUCT RECOMMENDATIONS (KNN)
# ==========================================

elif page == "Product Recommendations":

    st.subheader("Personalized Product Recommendations")

    st.write(
        "Find products that similar customers have purchased."
    )

    try:

        model_data = load_recommendation_model()

        customer_ids = model_data["customer_ids"]

        # Select customer

        selected_customer = st.selectbox(
            "Select Customer ID",
            customer_ids,
            format_func=lambda x: str(int(x))
        )

        st.divider()

        st.subheader("KNN Recommendation Settings")

        col1, col2 = st.columns(2)

        col1.metric(
            "KNN Neighbors",
            "5"
        )

        col2.metric(
            "Recommended Products",
            "5"
        )

        if st.button("Generate Recommendations"):

            similar, recommendations = recommend_products(
                model_data,
                customer_id=selected_customer,
                n_neighbors=5,
                top_n=5
            )

            st.divider()

            st.subheader("Recommended Products")

            if recommendations is None or recommendations.empty:

                st.info(
                    "No new product recommendations found."
                )

            else:

                st.success(
                    "Product recommendations generated successfully!"
                )

                st.dataframe(
                    recommendations,
                    use_container_width=True,
                    hide_index=True
                )

            st.divider()

            st.subheader("Similar Customers")

            if similar is None or similar.empty:

                st.info(
                    "No similar customers found."
                )

            else:

                st.dataframe(
                    similar,
                    use_container_width=True,
                    hide_index=True
                )

    except FileNotFoundError:

        st.error(
            "KNN model file not found. "
            "Please run recommendation.py first."
        )

    except Exception as e:

        st.error(
            "Unable to generate recommendations."
        )

        st.code(str(e))


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.caption(
    "Customer Segmentation System | "
    "RFM Analysis | K-Means Machine Learning | "
    "KNN Product Recommendations"
)
