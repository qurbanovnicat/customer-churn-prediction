import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# 1. Load Data
df = pd.read_csv("telecom_churn.csv")

# 2. Preprocessing & Train/Test Split
X = pd.get_dummies(df.drop(columns=["Customer_ID", "Churn"]), drop_first=True)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Train & Compare Models
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y_train)
lr_pred = lr.predict(X_test_scaled)
lr_prob = lr.predict_proba(X_test_scaled)[:, 1]

rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]

for name, pred, prob in [("Logistic Regression", lr_pred, lr_prob), ("Random Forest", rf_pred, rf_prob)]:
    print(f"=== {name} ===")
    print(f"Accuracy:  {accuracy_score(y_test, pred)*100:.2f}%")
    print(f"Precision: {precision_score(y_test, pred)*100:.2f}%")
    print(f"Recall:    {recall_score(y_test, pred)*100:.2f}%")
    print(f"F1-Score:  {f1_score(y_test, pred)*100:.2f}%")
    print(f"ROC-AUC:   {roc_auc_score(y_test, prob):.4f}\n")

# 4. Visualizations
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 150

# Chart 1: Churn Rate by Contract Type
contract_churn = df.groupby("Contract_Type")["Churn"].mean().sort_values(ascending=False) * 100
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(contract_churn.index, contract_churn.values, color=["#c0392b", "#e67e22", "#2e8b57"], width=0.55)
ax.set_title("Customer Churn Rate by Contract Type", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Contract Type", fontsize=11)
ax.set_ylabel("Churn Rate (%)", fontsize=11)
ax.set_ylim(0, max(contract_churn.values) + 10)
ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig("1_churn_by_contract.png")
plt.close()

# Chart 2: Confusion Matrix (Random Forest)
cm = confusion_matrix(y_test, rf_pred)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Stayed (0)", "Churned (1)"],
            yticklabels=["Stayed (0)", "Churned (1)"],
            annot_kws={"size": 14, "weight": "bold"}, ax=ax)
ax.set_title("Confusion Matrix — Random Forest Classifier", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Predicted Label", fontsize=11)
ax.set_ylabel("Actual Label", fontsize=11)
plt.tight_layout()
plt.savefig("2_confusion_matrix.png")
plt.close()

# Chart 3: Top Feature Importances (Random Forest)
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=True).tail(8)
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(importances.index, importances.values * 100, color="#1f4e79")
ax.set_title("Top 8 Features Driving Customer Churn (Random Forest)", fontsize=13, fontweight="bold", pad=12)
ax.set_xlabel("Feature Importance (%)", fontsize=11)
ax.bar_label(bars, fmt="%.1f%%", padding=4, fontsize=9)
ax.set_xlim(0, max(importances.values * 100) + 6)
plt.tight_layout()
plt.savefig("3_feature_importance.png")
plt.close()