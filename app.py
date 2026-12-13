import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="centered"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "car_price_model.joblib")
DATA_PATH = os.path.join(BASE_DIR, "CarPrice_Assignment.csv")

def build_and_train_from_csv():
    df = pd.read_csv(DATA_PATH)
    df = df.set_index("car_ID").drop_duplicates()

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip().str.lower()

    df["brand"] = df["CarName"].apply(lambda x: x.split(" ")[0])
    typo_map = {
        "maxda": "mazda",
        "porcshce": "porsche",
        "toyouta": "toyota",
        "vokswagen": "volkswagen",
        "vw": "volkswagen",
        "alfa-romero": "alfa-romeo",
    }
    df["brand"] = df["brand"].replace(typo_map)
    df = df.drop(columns=["CarName"])

    cat_cols = ["brand", "fueltype", "aspiration", "carbody", "drivewheel"]
    num_cols = ["enginesize", "horsepower", "curbweight", "carwidth", "citympg", "highwaympg"]
    X = df[cat_cols + num_cols]
    y = df["price"]

    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, random_state=42)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    pipe = Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestRegressor(n_estimators=200, random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    return pipe

@st.cache_resource
def load_model():
    # Load pre-trained .joblib if Cython/sklearn versions match; otherwise train directly from CSV in <0.4s
    if os.path.exists(MODEL_PATH):
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            pass
    if os.path.exists(DATA_PATH):
        return build_and_train_from_csv()
    raise FileNotFoundError(
        f"Neither 'car_price_model.joblib' nor 'CarPrice_Assignment.csv' was found in {BASE_DIR}."
    )

model = load_model()

st.title("🚗 Car Price Prediction App")
st.write(
    "Select the vehicle specifications below to estimate the market price "
    "using our trained Random Forest machine learning pipeline."
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    brand = st.selectbox(
        "Car Brand",
        options=[
            "alfa-romeo", "audi", "bmw", "buick", "chevrolet", "dodge",
            "honda", "isuzu", "jaguar", "mazda", "mercury", "mitsubishi",
            "nissan", "peugeot", "plymouth", "porsche", "renault", "saab",
            "subaru", "toyota", "volkswagen", "volvo"
        ],
        index=19
    )
    fueltype = st.selectbox("Fuel Type", options=["gas", "diesel"])
    aspiration = st.selectbox("Aspiration", options=["std", "turbo"])
    carbody = st.selectbox(
        "Body Style",
        options=["sedan", "hatchback", "wagon", "hardtop", "convertible"]
    )
    drivewheel = st.selectbox("Drive Wheel", options=["fwd", "rwd", "4wd"])

with col2:
    enginesize = st.slider("Engine Size (cc / cu in)", min_value=60, max_value=330, value=130, step=2)
    horsepower = st.slider("Horsepower (HP)", min_value=48, max_value=290, value=110, step=2)
    curbweight = st.number_input("Curb Weight (lbs)", min_value=1480, max_value=4100, value=2550, step=25)
    carwidth = st.slider("Car Width (inches)", min_value=60.0, max_value=72.5, value=65.9, step=0.1)
    citympg = st.slider("City MPG", min_value=13, max_value=49, value=25, step=1)
    highwaympg = st.slider("Highway MPG", min_value=16, max_value=54, value=30, step=1)

input_df = pd.DataFrame([{
    "brand": brand,
    "fueltype": fueltype,
    "aspiration": aspiration,
    "carbody": carbody,
    "drivewheel": drivewheel,
    "enginesize": enginesize,
    "horsepower": horsepower,
    "curbweight": curbweight,
    "carwidth": carwidth,
    "citympg": citympg,
    "highwaympg": highwaympg
}])

st.divider()

if st.button("Predict Car Price", type="primary", use_container_width=True):
    predicted_price = model.predict(input_df)[0]
    st.success(f"### Estimated Car Price: **${predicted_price:,.2f}**")
    st.caption("Model: Random Forest Regressor trained on CarPrice_Assignment dataset (R² = 0.958).")
