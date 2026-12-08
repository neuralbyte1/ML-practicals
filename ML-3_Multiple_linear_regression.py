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
    path = find_csv("Housing.csv")
    if path is not None:
        return pd.read_csv(path)
    print("Housing.csv not found, using synthetic stand-in data\n")
    rng = np.random.default_rng(42)
    size = 545
    area = np.clip(rng.lognormal(8.5, 0.4, size), 1650, 16200).round()
    bedrooms = rng.integers(1, 6, size)
    bathrooms = rng.integers(1, 4, size)
    stories = rng.integers(1, 5, size)
    parking = rng.integers(0, 4, size)
    price = (
        1.0e6
        + 380 * area
        + 3.0e5 * bedrooms
        + 1.1e6 * bathrooms
        + 4.0e5 * stories
        + 2.5e5 * parking
        + rng.normal(0, 9e5, size)
    )
    return pd.DataFrame(
        {
            "price": price.round(),
            "area": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "stories": stories,
            "parking": parking,
        }
    )


data = load_data()

print(data.head())
print()
data.info()
print()
print(data.isnull().sum())

X = data[["area", "bedrooms", "bathrooms"]]
y = data["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

result = pd.DataFrame({"Actual Price": y_test, "Predicted Price": y_pred})
print("\n", result)

print("\nMAE :", mean_absolute_error(y_test, y_pred))
print("MSE :", mean_squared_error(y_test, y_pred))
print("R2 Score :", r2_score(y_test, y_pred))

print("Intercept :", model.intercept_)
coefficients = pd.DataFrame({"Feature": X.columns, "Coefficient": model.coef_})
print("\nRegression Coefficients")
print(coefficients)

new_house = pd.DataFrame([[2500, 3, 3]], columns=X.columns)
predicted_price = model.predict(new_house)
print("\nPredicted House Price:", predicted_price[0])

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, color="blue")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red", linestyle="--")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual Price vs Predicted Price")
show_and_save("ML-3_actual_vs_predicted.png")

print("\nRegression Equation")
print(
    "Price =",
    model.intercept_,
    "+",
    model.coef_[0],
    "* Area +",
    model.coef_[1],
    "* Bedrooms +",
    model.coef_[2],
    "* Bathrooms",
)
