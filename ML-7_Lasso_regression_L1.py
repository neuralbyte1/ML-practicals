from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, Ridge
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
    path = find_csv("Advertising.csv")
    if path is not None:
        return pd.read_csv(path)
    print("Advertising.csv not found, using synthetic stand-in data\n")
    rng = np.random.default_rng(42)
    size = 200
    tv = rng.uniform(1, 300, size).round(1)
    radio = rng.uniform(0, 50, size).round(1)
    newspaper = rng.uniform(0, 115, size).round(1)
    sales = 3.0 + 0.046 * tv + 0.19 * radio + rng.normal(0, 1.7, size)
    return pd.DataFrame({"TV": tv, "Radio": radio, "Newspaper": newspaper, "Sales": sales.round(1)})


df = load_data()
print(df.head())

X = df[["TV", "Radio", "Newspaper"]]
y = df["Sales"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

ridge_model = Ridge(alpha=1)
ridge_model.fit(X_train_scaled, y_train)
y_pred_ridge = ridge_model.predict(X_test_scaled)

lasso_model = Lasso(alpha=0.1)
lasso_model.fit(X_train_scaled, y_train)
y_pred_lasso = lasso_model.predict(X_test_scaled)

ridge_mse = mean_squared_error(y_test, y_pred_ridge)
ridge_r2 = r2_score(y_test, y_pred_ridge)
lasso_mse = mean_squared_error(y_test, y_pred_lasso)
lasso_r2 = r2_score(y_test, y_pred_lasso)

print("\nRidge Regression")
print("MSE:", ridge_mse)
print("R2 Score:", ridge_r2)
print("\nLasso Regression")
print("MSE:", lasso_mse)
print("R2 Score:", lasso_r2)

coef_df = pd.DataFrame(
    {
        "Feature": X.columns,
        "Ridge Coefficient": ridge_model.coef_,
        "Lasso Coefficient": lasso_model.coef_,
    }
)
print("\nCoefficient Comparison")
print(coef_df)

selected_features = X.columns[lasso_model.coef_ != 0]
print("\nFeatures Selected by Lasso:")
print(selected_features)

positions = np.arange(len(X.columns))
plt.figure(figsize=(8, 5))
plt.bar(positions - 0.2, ridge_model.coef_, width=0.4, label="Ridge")
plt.bar(positions + 0.2, lasso_model.coef_, width=0.4, label="Lasso")
plt.xticks(positions, X.columns)
plt.xlabel("Features")
plt.ylabel("Coefficient Value")
plt.title("Ridge vs Lasso Coefficients")
plt.legend()
show_and_save("ML-7_ridge_vs_lasso.png")
