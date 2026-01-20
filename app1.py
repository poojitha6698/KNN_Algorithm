# Classification
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

# Page config
st.set_page_config(page_title="KNN Classifier", layout="wide")
st.title("📊 KNN Classification App")

# Sidebar
st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:
    # Load dataset
    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.write("Dataset Shape:", df.shape)

    # Select target column
    target_col = st.selectbox("Select Target Column", df.columns)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Handle categorical features
    X = pd.get_dummies(X)

    # Encode target if categorical
    if y.dtype == "object":
        y, class_names = pd.factorize(y)
    else:
        class_names = np.unique(y)

    # Feature scaling
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Train-test split
    test_size = st.slider("Test Size (%)", 10, 40, 20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size / 100, random_state=42
    )

    # K value
    k = st.slider("Number of Neighbors (K)", 1, 15, 5)

    # Train KNN model
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)

    # Predictions
    y_pred = knn.predict(X_test)

    # Results
    st.subheader("Model Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Accuracy", f"{accuracy_score(y_test, y_pred) * 100:.2f}%")

    with col2:
        st.write("Confusion Matrix")
        st.write(confusion_matrix(y_test, y_pred))

    st.subheader("Classification Report")
    st.text(classification_report(y_test, y_pred))

    # Manual Prediction
    st.subheader("🔮 Make a Prediction")

    input_data = []
    for col in df.drop(columns=[target_col]).columns:
        value = st.number_input(f"{col}", value=0.0)
        input_data.append(value)

    if st.button("Predict"):
        input_array = scaler.transform([input_data])
        prediction = knn.predict(input_array)
        st.success(f"Predicted Class: {class_names[prediction[0]]}")

else:
    st.info("Please upload a CSV file to start.")
