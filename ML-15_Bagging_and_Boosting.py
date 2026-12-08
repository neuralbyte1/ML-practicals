from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    BaggingClassifier,
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
)
from sklearn.metrics import accuracy_score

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
    path = find_csv("titanic.csv")
    if path is not None:
        return pd.read_csv(path)
    print("titanic.csv not found, using synthetic stand-in data\n")
    rng = np.random.default_rng(42)
    size = 891
    pclass = rng.choice([1, 2, 3], size, p=[0.24, 0.21, 0.55])
    sex = rng.choice(["male", "female"], size, p=[0.65, 0.35])
    age = rng.normal(30, 14, size).clip(0.5, 80).round(1)
    age[rng.random(size) < 0.2] = np.nan
    age_effect = np.where(np.isnan(age), 0, -0.02 * np.nan_to_num(age))
    logit = -0.3 + 2.4 * (sex == "female") - 0.9 * (pclass - 1) + age_effect + rng.normal(0, 0.8, size)
    survived = (rng.random(size) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame({"Survived": survived, "Pclass": pclass, "Sex": sex, "Age": age})


df = load_data()
print(df.head())

X = df[["Age", "Sex", "Pclass"]].copy()
y = df["Survived"]

X["Age"] = X["Age"].fillna(X["Age"].mean())
X["Sex"] = X["Sex"].map({"male": 0, "female": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

decision_tree = DecisionTreeClassifier(random_state=42)
decision_tree.fit(X_train, y_train)
accuracy_tree = accuracy_score(y_test, decision_tree.predict(X_test)) * 100
print("\nDecision Tree Accuracy:", round(accuracy_tree, 2), "%")

bagging = BaggingClassifier(
    estimator=DecisionTreeClassifier(random_state=42), n_estimators=10, random_state=42
)
bagging.fit(X_train, y_train)
accuracy_bagging = accuracy_score(y_test, bagging.predict(X_test)) * 100
print("Bagging Accuracy:", round(accuracy_bagging, 2), "%")

random_forest = RandomForestClassifier(n_estimators=100, random_state=42)
random_forest.fit(X_train, y_train)
accuracy_rf = accuracy_score(y_test, random_forest.predict(X_test)) * 100
print("Random Forest Accuracy:", round(accuracy_rf, 2), "%")

adaboost = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1, random_state=42),
    n_estimators=100,
    random_state=42,
)
adaboost.fit(X_train, y_train)
accuracy_ada = accuracy_score(y_test, adaboost.predict(X_test)) * 100
print("AdaBoost Accuracy:", round(accuracy_ada, 2), "%")

gradient_boosting = GradientBoostingClassifier(n_estimators=100, random_state=42)
gradient_boosting.fit(X_train, y_train)
accuracy_gb = accuracy_score(y_test, gradient_boosting.predict(X_test)) * 100
print("Gradient Boosting Accuracy:", round(accuracy_gb, 2), "%")

models = ["Decision Tree", "Bagging", "Random Forest", "AdaBoost", "Gradient Boosting"]
accuracies = [accuracy_tree, accuracy_bagging, accuracy_rf, accuracy_ada, accuracy_gb]

plt.figure(figsize=(10, 5))
bars = plt.bar(models, accuracies)
plt.bar_label(bars, fmt="%.1f")
plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.title("Comparison of Classification Models")
plt.ylim(0, 100)
plt.grid(axis="y")
show_and_save("ML-15_model_comparison.png")
