from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.metrics import accuracy_score, classification_report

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

feature_names = ["age", "income", "gender"]
X = df[feature_names]
y = df["loan_status"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tree_before = DecisionTreeClassifier(random_state=42)
tree_before.fit(X_train, y_train)
y_pred_before = tree_before.predict(X_test)
accuracy_before = accuracy_score(y_test, y_pred_before) * 100
print("\nAccuracy Before Pruning:", round(accuracy_before, 2), "%")
print("Tree depth before pruning:", tree_before.get_depth(), "| leaves:", tree_before.get_n_leaves())

tree_after = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=42)
tree_after.fit(X_train, y_train)
y_pred_after = tree_after.predict(X_test)
accuracy_after = accuracy_score(y_test, y_pred_after) * 100
print("\nAccuracy After Pruning:", round(accuracy_after, 2), "%")
print("Tree depth after pruning:", tree_after.get_depth(), "| leaves:", tree_after.get_n_leaves())

print("\nClassification Report After Pruning:")
print(classification_report(y_test, y_pred_after))

rules = export_text(tree_after, feature_names=feature_names)
print("\nClassification Rules After Pruning:")
print(rules)

plt.figure(figsize=(14, 6))
plot_tree(
    tree_before,
    feature_names=feature_names,
    class_names=["Denied", "Approved"],
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=8,
)
plt.title("Decision Tree Before Pruning (top 3 levels shown)")
show_and_save("ML-13_tree_before_pruning.png")

plt.figure(figsize=(10, 5))
plot_tree(
    tree_after,
    feature_names=feature_names,
    class_names=["Denied", "Approved"],
    filled=True,
    rounded=True,
    fontsize=8,
)
plt.title("Decision Tree After Pruning")
show_and_save("ML-13_tree_after_pruning.png")
