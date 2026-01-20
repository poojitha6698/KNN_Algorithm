import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="KNN Regressor", layout="wide")
st.title("KNN Regression App")

uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())
    st.write("Dataset Shape:", df.shape)

    target_col = st.selectbox("Select Target Column", df.columns)

    # ---------------- TARGET CHECK ----------------
    y = pd.to_numeric(df[target_col], errors="coerce")

    if y.isna().all():
        st.error(
            "Selected target column is NOT numeric.\n\n"
            "KNN Regressor requires a NUMERIC target.\n\n"
            "Please select a numeric column or use KNN Classifier."
        )
        st.stop()

    X = df.drop(columns=[target_col])
    X = pd.get_dummies(X)

    # ---------------- HANDLE NaN SAFELY ----------------
    imputer = SimpleImputer(strategy="mean")
    X = imputer.fit_transform(X)

    # Align X and y (remove rows where y is NaN)
    mask = ~y.isna()
    X = X[mask]
    y = y[mask]

    if X.shape[0] == 0:
        st.error("No valid rows left after cleaning. Check your dataset.")
        st.stop()

    # ---------------- SCALE ----------------
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Train-test split
    test_size = st.slider("Test Size (%)", 10, 40, 20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size / 100, random_state=42
    )

    # K value
    k = st.slider("Number of Neighbors (K)", 1, 20, 5)

    model = KNeighborsRegressor(n_neighbors=k)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # ---------------- RESULTS ----------------
    st.subheader("Model Performance")
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{mean_absolute_error(y_test, y_pred):.4f}")
    c2.metric("MSE", f"{mean_squared_error(y_test, y_pred):.4f}")
    c3.metric("R² Score", f"{r2_score(y_test, y_pred):.4f}")

    # ---------------- PREDICTION ----------------
    st.subheader("Make a Prediction")

    input_data = []
    for i in range(X.shape[1]):
        input_data.append(st.number_input(f"Feature {i+1}", value=0.0))

    if st.button("Predict"):
        input_array = np.array(input_data).reshape(1, -1)
        input_array = scaler.transform(input_array)
        prediction = model.predict(input_array)
        st.success(f"Predicted Value: {prediction[0]:.4f}")

else:
    st.info("Please upload a CSV file.")
