# 🔄 Customer Churn Prediction — End-to-End ML Pipeline


![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python) ![XGBoost](https://img.shields.io/badge/XGBoost-1.7-orange) ![scikit--learn](https://img.shields.io/badge/scikit--learn-1.3-F7931E?logo=scikit-learn) ![Streamlit](https://img.shields.io/badge/Streamlit-1.30-FF4B4B?logo=streamlit) ![License: MIT](https://img.shields.io/badge/License-MIT-green) ![Year](https://img.shields.io/badge/Year-2024-blueviolet)


> **Predicting which telecom customers will churn — with 92% ROC-AUC — using a production-ready ML pipeline, SHAP explainability, and an interactive Streamlit dashboard.**
>
> 📅 *Built in 2024 as part of a data science portfolio.*


---


## 📌 Problem Statement


Customer churn is one of the costliest challenges in subscription-based industries. Retaining an existing customer costs **5× less** than acquiring a new one. This project builds a full end-to-end machine learning system that:


- Identifies customers likely to churn **before they leave**
- Explains **why** a prediction was made (model transparency)
- Surfaces actionable insights for retention teams via an interactive dashboard


**Business Impact:** A model with 92% ROC-AUC on a 10,000-customer base, targeting the top 20% at-risk segment, can prevent ~$1.2M in annual revenue loss (based on average ARPU assumptions).


---


## 🗂️ Project Structure


```
customer-churn-prediction-ml/
│
├── data/
│   ├── raw/                    # Original Telco dataset
│   └── processed/              # Cleaned & feature-engineered data
│
├── notebooks/
│   ├── 01_EDA.ipynb            # Exploratory Data Analysis
│   ├── 02_Feature_Engineering.ipynb
│   ├── 03_Model_Training.ipynb
│   └── 04_SHAP_Explainability.ipynb
│
├── src/
│   ├── data_preprocessing.py   # Data cleaning & encoding pipeline
│   ├── feature_engineering.py  # Feature creation & selection
