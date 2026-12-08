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
    path = find_csv("Student_Marks.csv")
    if path is not None:
        return pd.read_csv(path)
    print("Student_Marks.csv not found, using synthetic stand-in data\n")
    rng = np.random.default_rng(42)
    courses = rng.integers(3, 9, 100)
    study = rng.uniform(0.2, 8, 100).round(3)
    marks = 4 + 5.4 * study + 0.6 * courses + rng.normal(0, 2.5, 100)
    return pd.DataFrame({"Number_courses": courses, "time_study": study, "Marks": marks.round(3)})


data = load_data()

print(data.head())
print()
data.info()
print()
print(data.isnull().sum())

X = data[["time_study"]]
y = data["Marks"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nMAE :", mean_absolute_error(y_test, y_pred))
print("MSE :", mean_squared_error(y_test, y_pred))
print("R2 Score :", r2_score(y_test, y_pred))
print("Slope :", model.coef_[0])
print("Intercept :", model.intercept_)

plt.figure(figsize=(8, 5))
plt.scatter(X_test, y_test, color="blue", label="Actual Marks")
X_plot = X_test.sort_values(by="time_study")
y_plot = model.predict(X_plot)
plt.plot(X_plot, y_plot, color="red", linewidth=2, label="Regression Line")
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Simple Linear Regression")
plt.legend()
show_and_save("ML-2_simple_linear_regression.png")
