# 🔄 Customer Churn Prediction — End-to-End ML Pipeline

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python) ![XGBoost](https://img.shields.io/badge/XGBoost-1.7-orange) ![scikit--learn](https://img.shields.io/badge/scikit--learn-1.3-F7931E?logo=scikit-learn) ![Streamlit](https://img.shields.io/badge/Streamlit-1.30-FF4B4B?logo=streamlit) ![License: MIT](https://img.shields.io/badge/License-MIT-green)

> **Predicting which telecom customers will churn — with 92% ROC-AUC — using a production-ready ML pipeline, SHAP explainability, and an interactive Streamlit dashboard.**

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
│   ├── train.py                # Model training & hyperparameter tuning
│   ├── evaluate.py             # Model evaluation & metrics
│   └── predict.py              # Inference pipeline
│
├── app/
│   └── streamlit_app.py        # Interactive dashboard
│
├── models/
│   └── xgboost_churn_model.pkl # Serialized trained model
│
├── reports/
│   └── figures/                # EDA & model performance plots
│
├── requirements.txt
├── config.yaml
└── README.md
```

---

## 🧪 Dataset

**Source:** [IBM Telco Customer Churn Dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (publicly available on Kaggle)

| Feature | Description |
|---|---|
| `tenure` | Months the customer has stayed |
| `MonthlyCharges` | Current monthly charge |
| `TotalCharges` | Total amount charged |
| `Contract` | Month-to-month / One year / Two year |
| `InternetService` | DSL / Fiber optic / No |
| `TechSupport` | Yes / No / No internet service |
| `Churn` | **Target variable** — Yes / No |

- **Rows:** 7,043 customers
- **Class imbalance:** ~26% churn rate (handled via SMOTE + scale_pos_weight)

---

## 🔬 Methodology

### 1. Exploratory Data Analysis
- Churn rate by contract type, tenure buckets, and service tier
- Correlation heatmaps and distribution plots
- Statistical tests (chi-square for categorical features)

### 2. Feature Engineering
- **Tenure buckets:** 0–12, 13–24, 25–48, 49+ months
- **Charge ratio:** MonthlyCharges / TotalCharges
- **Service count:** Sum of add-on services subscribed
- **Interaction features:** Contract × InternetService

### 3. Model Development

| Model | ROC-AUC | Precision | Recall | F1-Score |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.843 | 0.67 | 0.54 | 0.60 |
| Random Forest | 0.878 | 0.71 | 0.62 | 0.66 |
| **XGBoost (final)** | **0.921** | **0.78** | **0.74** | **0.76** |
| XGBoost + Optuna tuning | 0.924 | 0.79 | 0.75 | 0.77 |

**Hyperparameter tuning** performed with Optuna (100 trials, 5-fold stratified CV).

### 4. Model Explainability (SHAP)
- Global feature importance via SHAP summary plots
- Individual prediction explanations via SHAP waterfall plots
- Force plots for sales team interpretability

---

## 🏆 Key Results

- **ROC-AUC: 0.921** on held-out test set
- **Top 3 churn drivers:** Contract type, tenure, and fiber optic service
- Customers on **month-to-month contracts with fiber optic** service show 4.2× higher churn probability
- Model deployed as a Streamlit app enabling real-time scoring

---

## 🖥️ Interactive Dashboard

The Streamlit app allows users to:
1. **Upload a CSV** of customers for batch scoring
2. **Input individual customer data** for single predictions
3. **View SHAP explanations** for any prediction
4. **Explore EDA charts** interactively

### Run Locally

```bash
git clone https://github.com/yaksheshrao/customer-churn-prediction-ml.git
cd customer-churn-prediction-ml
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| **Language** | Python 3.10 |
| **Data Manipulation** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **ML Framework** | scikit-learn, XGBoost |
| **Explainability** | SHAP |
| **Hyperparameter Tuning** | Optuna |
| **Imbalanced Data** | imbalanced-learn (SMOTE) |
| **Dashboard** | Streamlit |
| **Experiment Tracking** | MLflow |
| **Version Control** | Git, GitHub |

---

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/yaksheshrao/customer-churn-prediction-ml.git
cd customer-churn-prediction-ml

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Reproducing Results

```bash
# Step 1: Data preprocessing
python src/data_preprocessing.py

# Step 2: Feature engineering
python src/feature_engineering.py

# Step 3: Train the model
python src/train.py --model xgboost --tune True

# Step 4: Evaluate the model
python src/evaluate.py

# Step 5: Run the app
streamlit run app/streamlit_app.py
```

---

## 📊 Sample Visualizations

| SHAP Summary Plot | Confusion Matrix | ROC Curve |
|---|---|---|
| Feature importance ranked by mean SHAP value | 78% precision, 74% recall on test set | AUC = 0.921 |

*(See `reports/figures/` for all generated plots)*

---

## 🔮 Future Work

- [ ] Deploy model API using FastAPI + Docker
- [ ] Add real-time churn monitoring with Apache Kafka
- [ ] Implement a feedback loop for model retraining
- [ ] A/B testing framework for retention intervention strategies
- [ ] Extend to multi-class churn risk tiers (Low / Medium / High)

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

## 🤝 Connect

If you found this project interesting, feel free to ⭐ star the repo and connect on [LinkedIn](https://linkedin.com/in/yaksheshrao)!

*Built as part of a data science portfolio to demonstrate end-to-end ML engineering skills.*
