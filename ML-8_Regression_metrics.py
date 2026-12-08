from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

BASE_DIR = Path(__file__).resolve().parent


def find_csv(file_name):
    for folder in (BASE_DIR, BASE_DIR / "data", Path.cwd()):
        if folder.is_dir():
            for candidate in folder.glob("*.csv"):
                if candidate.name.lower() == file_name.lower():
                    return candidate
    return None


def load_data():
    path = find_csv("student_marks.csv")
    if path is not None:
        return pd.read_csv(path)
    print("student_marks.csv not found, using synthetic stand-in data\n")
    rng = np.random.default_rng(42)
    courses = rng.integers(3, 9, 100)
    study = rng.uniform(0.2, 8, 100).round(3)
    marks = 4 + 5.4 * study + 0.6 * courses + rng.normal(0, 2.5, 100)
    return pd.DataFrame({"Number_courses": courses, "time_study": study, "Marks": marks.round(3)})


df = load_data()
print(df.head())

X = df[["time_study"]]
y = df["Marks"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

n = len(y_test)
p = X_test.shape[1]
adjusted_r2 = 1 - ((1 - r2) * (n - 1) / (n - p - 1))

print("\nRegression Model Evaluation:")
print("MSE:", mse)
print("MAE:", mae)
print("RMSE:", rmse)
print("R²:", r2)
print("Adjusted R²:", adjusted_r2)
