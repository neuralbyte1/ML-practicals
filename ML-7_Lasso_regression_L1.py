Experiment 7:- Lasso regression (L1)
Dataset:- Advertising Dataset
CODE:-
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import StandardScaler 
from sklearn.linear_model import Lasso, Ridge 
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("Advertising.csv") 
print(df.head())

X = df[['TV', 'Radio', 'Newspaper']] 
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=42)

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
print("Ridge Regression")
print("MSE:", ridge_mse) 
print("R2 Score:", ridge_r2) 
print("Lasso Regression") 
print("MSE:", lasso_mse) 
print("R2 Score:", lasso_r2)

coef_df = pd.DataFrame({'Feature': X.columns, 'Ridge Coefficient': 
ridge_model.coef_, 'Lasso Coefficient': lasso_model.coef_}) 
print("Coefficient Comparison") 
print(coef_df)

selected_features = X.columns[lasso_model.coef_ != 0] 
print("Features Selected by Lasso:") 
print(selected_features)

x = np.arange(len(X.columns)) 
plt.figure(figsize=(8, 5)) 
plt.bar(x - 0.2, ridge_model.coef_, width=0.4, label='Ridge') 
plt.bar(x + 0.2, lasso_model.coef_, width=0.4, label='Lasso') 
plt.xticks(x, X.columns) plt.xlabel("Features") 
plt.ylabel("Coefficient Value") 
plt.title("Ridge vs Lasso Coefficients") plt.legend() plt.show()
