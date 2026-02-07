# 🚀 Automated Fraud Detection in Transaction Data

A machine learning–powered web application for detecting fraudulent financial transactions.  
Built using **Streamlit** and a **CatBoost classifier**, this app supports both **batch prediction** and **single transaction fraud scoring** with an interactive UI.

🔗 **Live App Demo**  
https://automated-fraud-detection-daqu9axmiowjb5c3agbwk3.streamlit.app/

---

## 📖 Project Overview

Financial fraud detection is a critical problem in modern digital payment systems.  
This project demonstrates an **end-to-end machine learning pipeline**, from data preprocessing and model training to deployment as a web application.

The app allows users to:
- Upload transaction datasets and predict fraud probabilities in batch
- Enter a single transaction and instantly check if it is fraudulent
- Download prediction results for further analysis

---

## ✨ Features

- ✅ Batch fraud prediction using CSV upload  
- ✅ Single transaction fraud prediction  
- ✅ Probability-based fraud scoring  
- ✅ CatBoost ML model (robust for tabular data)  
- ✅ Modern, user-friendly Streamlit UI  
- ✅ Fully deployed on Streamlit Community Cloud  

---

## 🧠 Machine Learning Model

- **Algorithm:** CatBoost Classifier  
- **Why CatBoost?**
  - Handles tabular data efficiently
  - Works well with imbalanced datasets
  - Strong performance without heavy feature scaling

The model outputs a **fraud probability score**, which is used to classify transactions as:
- ✅ Genuine  
- ⚠️ Fraudulent (based on a tuned threshold)

---

## 🛠️ Tech Stack

- **Python**
- **Streamlit** – Web application framework  
- **CatBoost** – Machine learning model  
- **Pandas & NumPy** – Data processing  
- **Scikit-learn** – Supporting ML utilities  

---

## 📂 Project Structure

