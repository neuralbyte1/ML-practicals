from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def find_csv(file_name):
    for folder in (BASE_DIR, BASE_DIR / "data", Path.cwd()):
        if folder.is_dir():
            for candidate in folder.glob("*.csv"):
                if candidate.name.lower() == file_name.lower():
                    return candidate
    return None


def show_and_save(file_name):
    plt.tight_layout()
    plt.savefig(OUT_DIR / file_name, dpi=120)
    plt.show()


def load_data():
    path = find_csv("loan.csv")
    if path is not None:
        return pd.read_csv(path)
    print("loan.csv not found, using synthetic stand-in data\n")
    rng = np.random.default_rng(42)
    size = 600
    age = rng.integers(21, 66, size)
    income = rng.normal(70000, 25000, size).clip(15000, 160000).round(-2)
    gender = rng.choice(["Male", "Female"], size)
    score = (income - 60000) / 20000 + (age - 40) / 25 + rng.normal(0, 0.9, size)
    status = np.where(score > 0, "Approved", "Denied")
    return pd.DataFrame(
        {"age": age, "income": income, "gender": gender, "loan_status": status}
    )


df = load_data()
print(df.head())

df["gender"] = df["gender"].map({"Male": 0, "Female": 1})
df["loan_status"] = df["loan_status"].map({"Denied": 0, "Approved": 1})

X = df[["age", "income", "gender"]]
y = df["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = DecisionTreeClassifier(criterion="gini", random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\nDecision Tree Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

plt.figure(figsize=(12, 7))
plot_tree(
    model,
    feature_names=["age", "income", "gender"],
    class_names=["Denied", "Approved"],
    filled=True,
    max_depth=3,
    fontsize=8,
)
plt.title("Decision Tree - Loan Approval Prediction (top 3 levels shown)")
show_and_save("ML-12_decision_tree.png")
