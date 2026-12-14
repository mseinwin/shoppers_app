
import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import os


# 1. PAGE SETUP

st.set_page_config(
    page_title="Online Shopper Segmentation",
    layout="wide"
)

st.title("Online Shoppers Behavior Analysis")

with st.sidebar:
    st.image("seinwin.jpg")
    st.text("Student Name: Mg Sein Win")
    st.text("Student ID: PIUS20240090")
    st.text("Academic Year: Class of 2028")


# 2. LOAD THE TRAINED MODEL

model_file = "online_shoppers_intension.pkl"
data_file = "online_shoppers_intention.csv"

if not os.path.exists(model_file):
    st.error(f"Sorry, {model_file} could not be found.")
    st.stop()

try:
    with open(model_file, "rb") as f:
        model_data = pickle.load(f)

    preprocessor = model_data["preprocessor"]
    kmeans = model_data["kmeans"]
    feature_list = model_data["feature_columns"]
    k = model_data["chosen_k"]

except Exception as e:
    st.error(f"Error loading the model: {e}")
    st.stop()


# 3. LOAD THE DATASET AND ASSIGN CLUSTERS

if not os.path.exists(data_file):
    st.error(f"Cannot find {data_file}.")
    st.stop()

df = pd.read_csv(data_file).drop_duplicates()

# Check whether all required model features exist
missing_features = [
    feature for feature in feature_list
    if feature not in df.columns
]

if missing_features:
    st.error(f"Missing required dataset features: {missing_features}")
    st.stop()

# Transform the dataset using the saved preprocessor
X_processed = preprocessor.transform(df[feature_list])

# Assign cluster labels
df["cluster"] = kmeans.predict(X_processed)

cluster_values = sorted(df["cluster"].unique())

# Separate numerical and categorical features
categorical_names = ["Month", "VisitorType", "Weekend"]

numeric_features = [
    column for column in feature_list
    if column not in categorical_names
]

categorical_features = [
    column for column in feature_list
    if column in categorical_names
]


# 4. PREDICT CLUSTER FOR A NEW SHOPPER


st.header("1. Predict Cluster for a New Shopper")

st.write(
    "Please enter the shopper's browsing behavior "
    "to identify which customer segment they belong to."
)

st.subheader("Numerical Information")

number_values = {}

col1, col2 = st.columns(2)

for index, feature in enumerate(numeric_features):

    default_value = float(df[feature].median())

    with (col1 if index % 2 == 0 else col2):

        number_values[feature] = st.number_input(
            feature,
            value=default_value,
            format="%.3f"
        )

st.subheader("Categorical Information")

categorical_values = {}

col3, col4 = st.columns(2)

for index, feature in enumerate(categorical_features):

    options = list(df[feature].dropna().unique())

    if not options:
        st.error(f"No available values for {feature}.")
        st.stop()

    with (col3 if index % 2 == 0 else col4):

        categorical_values[feature] = st.selectbox(
            feature,
            options
        )


# 5. PREDICTION AND CLUSTER INTERPRETATION

cluster_message = {
    0: {
        "name": "Highly Engaged Shopper",
        "description": (
            "You demonstrate strong interest in online shopping. "
            "You visit more product pages and spend more time "
            "exploring products. Your browsing behavior shows "
            "a relatively high purchasing tendency. Thank you!"
        )
    },

    1: {
        "name": "Moderate Engagement Shopper",
        "description": (
            "You demonstrate some interest in products, but your "
            "browsing engagement and purchasing tendency are "
            "relatively moderate. Keep exploring and you may find "
            "items that match your interests. Thank you!"
        )
    },

    2: {
        "name": "Low Engagement Shopper",
        "description": (
            "Your browsing behavior shows relatively low purchasing "
            "tendency. Although you visit product pages, your session "
            "behavior indicates lower engagement and a lower likelihood "
            "of completing a purchase. Thank you!"
        )
    }
}

if st.button("Predict Cluster", type="primary"):

    # Combine numerical and categorical inputs
    new_shopper = {}

    for feature in feature_list:

        if feature in number_values:
            new_shopper[feature] = number_values[feature]

        else:
            new_shopper[feature] = categorical_values[feature]

    # Convert the input into a DataFrame
    new_data = pd.DataFrame(
        [new_shopper],
        columns=feature_list
    )

    # Apply the same preprocessing used during training
    new_data_processed = preprocessor.transform(new_data)

    # Predict the cluster
    prediction = int(kmeans.predict(new_data_processed)[0])

    st.success(f"Your predicted cluster is: Cluster {prediction}")

    # Display cluster interpretation
    if prediction in cluster_message:

        result = cluster_message[prediction]

        st.subheader(result["name"])
        st.write(result["description"])

    else:
        st.subheader(f"Cluster {prediction}")
        st.write(
            "Your browsing behavior belongs to this customer segment. "
            "Further analysis is needed to interpret this cluster."
        )


# 6. EXPLORE CLUSTERS

st.header("2. Explore Customer Clusters")

st.write(
    "Explore the clustering results, examine customer sessions, "
    "and compare the characteristics of different clusters."
)

# Sidebar controls for exploration
with st.sidebar:

    st.divider()
    st.title("Cluster Exploration Parameters")

    x_feature = st.selectbox(
        "Select X-axis feature",
        numeric_features
    )

    y_feature = st.selectbox(
        "Select Y-axis feature",
        numeric_features,
        index=min(1, len(numeric_features) - 1)
    )

    cluster_choice = st.selectbox(
        "Select cluster to view",
        cluster_values
    )


# 7. CLUSTER DATA TABLE

st.subheader(f"Cluster Results (K = {k})")

col_table, col_chart = st.columns(2)

with col_table:

    st.write(f"Data in Cluster {cluster_choice}")

    selected_cluster = df[
        df["cluster"] == cluster_choice
    ]

    st.dataframe(
        selected_cluster,
        use_container_width=True
    )

    if st.checkbox("Show full dataset"):

        st.subheader("Complete Dataset")

        st.dataframe(
            df,
            use_container_width=True
        )

# ==================================================
# 8. CLUSTER VISUALIZATION
# ==================================================

with col_chart:

    st.subheader("Cluster Visualization")

    fig, ax = plt.subplots(figsize=(7, 5))

    for cluster_number in cluster_values:

        cluster_data = df[
            df["cluster"] == cluster_number
        ]

        ax.scatter(
            cluster_data[x_feature],
            cluster_data[y_feature],
            label=f"Cluster {cluster_number}",
            alpha=0.6
        )

    ax.set_xlabel(x_feature)
    ax.set_ylabel(y_feature)
    ax.set_title("Customer Segmentation Using K-Means")
    ax.legend()

    st.pyplot(fig)

    plt.close(fig)

st.caption(
    "The chart uses original feature values. Centroids are not shown "
    "because the model was trained using scaled and encoded features."
)
