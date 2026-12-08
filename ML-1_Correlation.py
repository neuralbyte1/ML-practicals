from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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
    path = find_csv("student_performance.csv")
    if path is not None:
        return pd.read_csv(path)
    print("student_performance.csv not found, using synthetic stand-in data\n")
    rng = np.random.default_rng(42)
    hours = rng.uniform(1, 40, 200).round(1)
    attendance = np.clip(60 + 0.8 * hours + rng.normal(0, 8, 200), 40, 100).round(1)
    score = np.clip(30 + 1.3 * hours + 0.2 * attendance + rng.normal(0, 6, 200), 0, 100).round(1)
    return pd.DataFrame({"Study Hours": hours, "Attendance": attendance, "Exam Score": score})


data = load_data()

print(data.head())

print("\nCorrelation Matrix")
print(data.corr(numeric_only=True))

X = data[["Study Hours"]]
y = data["Exam Score"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nMAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

order = np.argsort(X_test["Study Hours"].to_numpy())

plt.figure(figsize=(8, 5))
plt.scatter(X_test["Study Hours"], y_test, color="blue", label="Actual")
plt.plot(X_test["Study Hours"].to_numpy()[order], y_pred[order], color="red", linewidth=2, label="Regression Line")
plt.xlabel("Study Hours")
plt.ylabel("Exam Score")
plt.title("Study Hours vs Exam Score")
plt.legend()
show_and_save("ML-1_study_hours_vs_score.png")
