import streamlit as st
from PIL import Image
import pandas as pd
import base64

# Custom CSS for modern look
def local_css():
    st.markdown("""
        <style>
        body {
            background-color: #f5f7fa;
        }
        .main {
            background-color: #fff;
            border-radius: 16px;
            padding: 2rem 2rem 2rem 2rem;
            box-shadow: 0 4px 24px rgba(0,0,0,0.08);
        }
        .stButton>button {
            background: linear-gradient(90deg, #1e3c72 0%, #2a5298 100%);
            color: white;
            border-radius: 8px;
            font-weight: 600;
            padding: 0.5rem 1.5rem;
        }
        .stTextInput>div>div>input {
            border-radius: 8px;
            border: 1px solid #2a5298;
        }
        .stDataFrame {
            border-radius: 8px;
            overflow: hidden;
        }
        .title {
            font-size: 2.7rem;
            font-weight: 800;
            color: #2563eb;
            margin-bottom: 0.5rem;
            background: linear-gradient(90deg, #2563eb 0%, #1e3c72 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }
        .subtitle {
            font-size: 1.2rem;
            color: #6366f1;
            margin-bottom: 2rem;
        }
        .process-flow-container {
            background: linear-gradient(90deg, #38bdf8 0%, #6366f1 100%);
            border-radius: 18px;
            padding: 2rem 2rem 1.5rem 2rem;
            box-shadow: 0 6px 32px rgba(30,60,114,0.10);
            margin-bottom: 2.5rem;
        }
        .process-flow-title {
            font-size: 1.7rem;
            font-weight: 700;
            color: #fff;
            display: flex;
            align-items: center;
            gap: 0.7rem;
            margin-bottom: 1.5rem;
        }
        .process-step {
            background: #e0e7ff;
            border-radius: 14px;
            padding: 1.1rem 1.5rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 2px 8px rgba(99,102,241,0.08);
            color: #3730a3;
        }
        .process-step b {
            color: #2563eb;
            font-size: 1.1rem;
        }
        .process-step .desc {
            color: #6366f1;
            font-size: 1rem;
        }
        </style>
    """, unsafe_allow_html=True)

local_css()


# Title and subtitle with new color and style
st.markdown('<div class="title">Automated Fraud Detection in Transaction Data</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Leveraging Machine Learning Pipelines with CatBoost</div>', unsafe_allow_html=True)

# Modern Process Flow Section
st.markdown('''
<div class="process-flow-container">
    <div class="process-flow-title">
        <span style="font-size:2rem;">🛠️</span> Process Flow
    </div>
    <div class="process-step"><b>1. Data Collection</b><br><span class="desc">Gather transactional data from various sources.</span></div>
    <div class="process-step"><b>2. Data Preprocessing</b><br><span class="desc">Clean, transform, and engineer features for model input.</span></div>
    <div class="process-step"><b>3. Model Training</b><br><span class="desc">Train CatBoost model on labeled transaction data.</span></div>
    <div class="process-step"><b>4. Model Evaluation</b><br><span class="desc">Assess model performance using metrics like AUC, Precision, Recall.</span></div>
    <div class="process-step"><b>5. Fraud Prediction</b><br><span class="desc">Predict fraudulent transactions in real-time or batch mode.</span></div>
    <div class="process-step"><b>6. Visualization & Reporting</b><br><span class="desc">Visualize results and generate actionable insights.</span></div>
</div>
''', unsafe_allow_html=True)


# File uploader for user data
data_file = st.file_uploader("Upload Transaction Data (CSV)", type=["csv"])


import os
import numpy as np
from catboost import CatBoostClassifier
import pickle


# Load CatBoost model
@st.cache_resource(show_spinner=False)
def load_model():
    model_path = os.path.join(os.getcwd(), "catboost_fraud_model.cbm")
    model = CatBoostClassifier()
    model.load_model(model_path)
    return model

# Load feature list used for training (must be saved as features.pkl or features.txt)
def load_feature_list():
    feature_path_pkl = os.path.join(os.getcwd(), "X_train_columns.pkl")
    feature_path_txt = os.path.join(os.getcwd(), "features.txt")
    if os.path.exists(feature_path_pkl):
        with open(feature_path_pkl, "rb") as f:
            features = pickle.load(f)
        return features
    elif os.path.exists(feature_path_txt):
        with open(feature_path_txt, "r") as f:
            features = [line.strip() for line in f.readlines() if line.strip()]
        return features
    else:
        return None



# Categorical features as used in the notebook (one-hot encoded: type_CASH_OUT, type_TRANSFER, etc.)
# The model was trained with one-hot encoded 'type' columns, so CAT_FEATURES should be empty.
CAT_FEATURES = []

def predict_fraud(model, df):
    # Try to drop label column if present
    # Drop columns not used in the model (as per notebook: nameOrig, nameDest, type, isFlaggedFraud, isFraud, label, target)
    drop_cols = [col for col in ["is_fraud", "label", "target", "type", "nameOrig", "nameDest", "isFlaggedFraud"] if col in df.columns]
    X = df.drop(columns=drop_cols) if drop_cols else df

    # Ensure all columns are float (as expected by CatBoost for one-hot encoded features)
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
    X = X.fillna(0)

    # Align columns to match training feature order
    features = load_feature_list()
    if features is not None:
        missing = [col for col in features if col not in X.columns]
        for col in missing:
            X[col] = 0
        X = X[features]
    preds = model.predict_proba(X)[:, 1]
    return preds

# --- Batch Prediction Section ---
st.markdown("""
---
#### Batch Prediction
""")
if data_file:

    df = pd.read_csv(data_file)
    st.markdown("#### Preview of Uploaded Data")
    st.dataframe(df.head())

    # Show column names and types to help user identify categorical features
    st.markdown("#### Column Names and Data Types")
    col_info = pd.DataFrame({
        'Column': df.columns,
        'Type': [str(df[col].dtype) for col in df.columns],
        'Sample Value': [df[col].iloc[0] for col in df.columns]
    })
    st.dataframe(col_info)

    # Load model and predict
    try:
        model = load_model()
        if st.button("Run Fraud Prediction"):
            with st.spinner("Predicting fraud..."):
                preds = predict_fraud(model, df)
                df_result = df.copy()
                df_result["Fraud Probability"] = preds
                st.success("Prediction complete!")
                st.markdown("#### Prediction Results (Top 10)")
                st.dataframe(df_result.head(10))
                st.download_button(
                    label="Download Results as CSV",
                    data=df_result.to_csv(index=False),
                    file_name="fraud_predictions.csv",
                    mime="text/csv"
                )
    except Exception as e:
        st.error(f"Error loading model or predicting: {e}")
else:
    st.info("Upload a CSV file to get started with fraud detection.")

# --- Single Transaction Prediction Section ---
st.markdown("""
---
#### Single Transaction Prediction
Enter details for a single transaction to predict the probability of fraud.
""")




# Streamlined single transaction input form using only relevant features
form_columns = [
    'step', 'type', 'amount',
    'hour_of_day', 'is_high_risk_step_period'
]

type_options = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT"]

# Custom CSS for the single transaction form background
st.markdown('''
<div class="process-flow-container" style="margin-bottom:2.5rem;">
    <div class="process-flow-title">
        <span style="font-size:1.5rem;">🔎</span> Single Transaction Input
    </div>
    <div id="single-txn-form-area">
''', unsafe_allow_html=True)

with st.form("single_txn_form"):
    single_input = {}

    for feat in form_columns:
        if feat == 'type':
            single_input[feat] = st.selectbox("Transaction Type", type_options)
        elif feat in ['step', 'hour_of_day', 'is_high_risk_step_period']:
            single_input[feat] = st.number_input(
                feat, min_value=0, step=1, value=1 if feat == 'step' else 0
            )
        elif feat == 'amount':
            single_input[feat] = st.number_input(feat, min_value=0.0, format="%f")
        else:
            single_input[feat] = st.text_input(feat)

    submitted = st.form_submit_button("Predict Single Transaction")

if submitted:
    try:
        model = load_model()
        input_df = pd.DataFrame([single_input])

        if 'type' in input_df.columns:
            input_df = pd.get_dummies(input_df, columns=['type'])

        features = load_feature_list()
        if features is not None:
            for col in features:
                if col not in input_df.columns:
                    input_df[col] = 0
            input_df = input_df[features]

        for col in input_df.columns:
            input_df[col] = pd.to_numeric(input_df[col], errors='coerce')
        input_df = input_df.fillna(0)

        THRESHOLD = 0.911
        prob = model.predict_proba(input_df)[0, 1]

        if prob >= THRESHOLD:
            st.error("⚠️ Fraudulent Transaction Detected")
        else:
            st.success("✅ Genuine Transaction")

        st.progress(int(prob * 100))

    except Exception as e:
        st.error(f"Error predicting single transaction: {e}")




# Close the custom background div
st.markdown('</div></div>', unsafe_allow_html=True)


# About Section in Sidebar
st.sidebar.markdown("""
<div style='font-size:1.1rem; font-weight:700; color:#fff; margin-bottom:0.5rem;'>About This App</div>
<div style='font-size:1rem; color:#fff;'>
This interactive dashboard demonstrates an end-to-end machine learning pipeline for detecting fraudulent transactions using CatBoost.<br><br>
<b>Features:</b>
<ul style='margin-top:0; margin-bottom:0; color:#fff;'>
<li>Batch and single transaction fraud prediction</li>
<li>Modern, engaging UI</li>
<li>Customizable process flow</li>
</ul>
<br>
</div>
""", unsafe_allow_html=True)
