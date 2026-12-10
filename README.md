# 📡 Telecom Customer Churn Prediction (Machine Learning)

An end-to-end **Machine Learning classification** project analyzing **2,000 telecom customer records** to predict customer churn and identify the key behavioral and contract factors driving attrition.

---

## 🤖 Model Performance Comparison

Two classification models were trained and evaluated on an 80/20 stratified train-test split:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **76.50%** | 68.75% | **56.62%** | **62.10%** | **0.8405** |
| **Random Forest Classifier** | 76.25% | **69.90%** | 52.94% | 60.25% | 0.8158 |

* **Overall Dataset Churn Rate:** 33.9%
* **Best Performing Model:** **Logistic Regression** achieved the highest ROC-AUC (**0.8405**) and Recall (**56.62%**), making it stronger for catching at-risk customers early, while **Random Forest** provided clear non-linear feature importance rankings.

---

## 📊 Key Visualizations & Business Insights

### 1. Churn Rate by Contract Type
Customers on **Month-to-Month** contracts churn at **49.9%**, compared to only **17.0%** for One-Year and **11.5%** for Two-Year contracts.

![Churn by Contract](1_churn_by_contract.png)

### 2. Confusion Matrix (Random Forest)
Out of 400 test customers, the model correctly identifies 233 retained customers and 72 churned customers, maintaining ~70% precision on churn alerts.

![Confusion Matrix](2_confusion_matrix.png)

### 3. Top Features Driving Customer Churn
**Tenure (19.6%)**, **Monthly Charges (18.1%)**, **Total Charges (15.0%)**, **Contract Type**, and **Support Calls (10.4%)** are the strongest predictors of customer attrition.

![Feature Importance](3_feature_importance.png)

---

## 🛠️ Tech Stack & Project Structure

* **Language:** Python 3
* **Libraries:** `pandas`, `scikit-learn`, `matplotlib`, `seaborn`
* **Files:**
  * `telecom_churn.csv` — Dataset containing 2,000 customer records and 10 features
  * `churn_prediction.py` — Data preprocessing, model training, evaluation, and visualization pipeline
  * `1_churn_by_contract.png`, `2_confusion_matrix.png`, `3_feature_importance.png` — Visual outputs

---

## 🚀 How to Run

```bash
pip install pandas scikit-learn matplotlib seaborn
python churn_prediction.py
