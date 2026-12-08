from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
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
    path = find_csv("Salary_Data.csv")
    if path is not None:
        return pd.read_csv(path)
    print("Salary_Data.csv not found, using synthetic stand-in data\n")
    rng = np.random.default_rng(42)
    years = np.sort(rng.uniform(1.1, 10.5, 30)).round(1)
    salary = 28000 + 6500 * years + 450 * years**2 + rng.normal(0, 4000, 30)
    return pd.DataFrame({"YearsExperience": years, "Salary": salary.round(2)})


data = load_data()

print(data.head())
print()
data.info()
print()
print(data.isnull().sum())

X = data[["YearsExperience"]]
y = data["Salary"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
linear_pred = linear_model.predict(X_test)

poly = PolynomialFeatures(degree=2)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

poly_model = LinearRegression()
poly_model.fit(X_train_poly, y_train)
poly_pred = poly_model.predict(X_test_poly)

print("\nLinear Regression")
print("MAE :", mean_absolute_error(y_test, linear_pred))
print("MSE :", mean_squared_error(y_test, linear_pred))
print("R2 Score :", r2_score(y_test, linear_pred))
print("\nPolynomial Regression")
print("MAE :", mean_absolute_error(y_test, poly_pred))
print("MSE :", mean_squared_error(y_test, poly_pred))
print("R2 Score :", r2_score(y_test, poly_pred))

comparison = pd.DataFrame(
    {
        "Actual Salary": y_test.values,
        "Linear Prediction": linear_pred,
        "Polynomial Prediction": poly_pred,
    }
)
print("\n", comparison)

plt.figure(figsize=(8, 5))
plt.scatter(X, y, label="Actual Data")
plt.plot(X, linear_model.predict(X), color="red", label="Linear Regression")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Linear Regression: Experience vs Salary")
plt.legend()
show_and_save("ML-4_linear_fit.png")

X_curve = pd.DataFrame(
    np.linspace(X["YearsExperience"].min(), X["YearsExperience"].max(), 100),
    columns=["YearsExperience"],
)
y_curve = poly_model.predict(poly.transform(X_curve))

plt.figure(figsize=(9, 6))
plt.scatter(X, y, label="Actual Data")
plt.plot(X_curve, linear_model.predict(X_curve), linewidth=2, label="Linear Regression")
plt.plot(X_curve, y_curve, linewidth=2, label="Polynomial Regression")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Linear vs Polynomial Regression")
plt.legend()
show_and_save("ML-4_linear_vs_polynomial.png")

new_experience = pd.DataFrame([[8]], columns=["YearsExperience"])
linear_salary = linear_model.predict(new_experience)
poly_salary = poly_model.predict(poly.transform(new_experience))
print("\nLinear Regression Prediction (8 years):", linear_salary[0])
print("Polynomial Regression Prediction (8 years):", poly_salary[0])
