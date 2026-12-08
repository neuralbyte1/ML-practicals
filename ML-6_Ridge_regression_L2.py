from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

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
    bedrooms = np.clip(np.round(2 + area / 6000 + rng.normal(0, 0.8, size)), 1, 6).astype(int)
    bathrooms = np.clip(np.round(1 + bedrooms / 3 + rng.normal(0, 0.5, size)), 1, 4).astype(int)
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


df = load_data()
print(df.head())

X = df[["area", "bedrooms", "bathrooms", "stories", "parking"]]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
y_pred_lr = lr_model.predict(X_test_scaled)

ridge_model = Ridge(alpha=10)
ridge_model.fit(X_train_scaled, y_train)
y_pred_ridge = ridge_model.predict(X_test_scaled)

lr_mse = mean_squared_error(y_test, y_pred_lr)
ridge_mse = mean_squared_error(y_test, y_pred_ridge)
lr_r2 = r2_score(y_test, y_pred_lr)
ridge_r2 = r2_score(y_test, y_pred_ridge)

print("\nLinear Regression")
print("MSE:", lr_mse)
print("R2 Score:", lr_r2)
print("\nRidge Regression")
print("MSE:", ridge_mse)
print("R2 Score:", ridge_r2)

coef_df = pd.DataFrame(
    {
        "Feature": X.columns,
        "Linear Regression": lr_model.coef_,
        "Ridge Regression": ridge_model.coef_,
    }
)
print("\nModel Coefficients")
print(coef_df)

plt.figure(figsize=(8, 5))
positions = np.arange(len(X.columns))
plt.bar(positions - 0.2, lr_model.coef_, width=0.4, label="Linear Regression")
plt.bar(positions + 0.2, ridge_model.coef_, width=0.4, label="Ridge Regression")
plt.xticks(positions, X.columns)
plt.xlabel("Features")
plt.ylabel("Coefficient Value")
plt.title("Effect of Ridge Regularization")
plt.legend()
show_and_save("ML-6_ridge_coefficients.png")
