import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, RocCurveDisplay)
import matplotlib.pyplot as plt
import seaborn as sns
np.random.seed(42)
n = 500

data = pd.DataFrame({
    'income': np.random.randint(20000, 120000, n),
    'age': np.random.randint(21, 65, n),
    'loan_amount': np.random.randint(1000, 50000, n),
    'num_of_credit_cards': np.random.randint(1, 6, n),
    'payment_history': np.random.choice(['good', 'average', 'poor'], n),
    'existing_debts': np.random.randint(0, 40000, n),
    'defaulted_before': np.random.choice(['yes', 'no'], n)
})

data['credit_score_label'] = np.where(
    (data['payment_history'] == 'good') &
    (data['existing_debts'] < 15000) &
    (data['income'] > 40000),
    1, 0
)

print("Sample data:")
print(data.head())

le = LabelEncoder()
for col in data.select_dtypes(include=['object']).columns:
    data[col] = le.fit_transform(data[col])

X = data.drop('credit_score_label', axis=1)
y = data['credit_score_label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier()
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_pred)
    })

results_df = pd.DataFrame(results)
print("\nModel Performance Comparison:\n")
print(results_df)
best_model = RandomForestClassifier()
best_model.fit(X_train, y_train)

RocCurveDisplay.from_estimator(best_model, X_test, y_test)
plt.title("ROC Curve - Random Forest")
plt.show()
importances = best_model.feature_importances_
feat_names = X.columns

sns.barplot(x=importances, y=feat_names)
plt.title("Feature Importance (Random Forest)")
plt.show()
