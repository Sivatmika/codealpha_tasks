# =========================================================
# TASK 4: Disease Prediction from Medical Data
# =========================================================
# Datasets: Breast Cancer, Diabetes (built-in from sklearn)
# Objective: Predict the possibility of diseases from patient data
# Algorithms: Logistic Regression, SVM, Random Forest, XGBoost
# =========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# ------------------------------------------
# Function to Train, Evaluate and Plot
# ------------------------------------------
def evaluate_dataset(X, y, dataset_name):
    print(f"\n==============================")
    print(f" Dataset: {dataset_name}")
    print(f"==============================")
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "SVM": SVC(kernel="rbf", probability=True),
        "Random Forest": RandomForestClassifier(random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
    }

    results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results[name] = acc
        
        print(f"\n🔹 {name} Accuracy: {acc:.3f}")
        print(classification_report(y_test, y_pred))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(5,4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f"{dataset_name}: {name} - Confusion Matrix")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.tight_layout()
        plt.show()
    
    # Accuracy Comparison
    plt.figure(figsize=(8,5))
    sns.barplot(x=list(results.keys()), y=list(results.values()), palette='viridis')
    plt.title(f"{dataset_name}: Model Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    for i, v in enumerate(results.values()):
        plt.text(i, v + 0.01, f"{v:.2f}", ha='center', fontweight='bold')
    plt.tight_layout()
    plt.show()

# ------------------------------------------
# 1️⃣ Breast Cancer Dataset (Classification)
# ------------------------------------------
data_bc = load_breast_cancer()
X_bc = pd.DataFrame(data_bc.data, columns=data_bc.feature_names)
y_bc = pd.Series(data_bc.target)

evaluate_dataset(X_bc, y_bc, "Breast Cancer")

# ------------------------------------------
# 2️⃣ Diabetes Dataset (converted to classification)
# ------------------------------------------
data_db = load_diabetes()
X_db = pd.DataFrame(data_db.data, columns=data_db.feature_names)
y_db = pd.Series((data_db.target > data_db.target.mean()).astype(int))  # 1 = high risk, 0 = low risk

evaluate_dataset(X_db, y_db, "Diabetes (High vs Low Risk)")
