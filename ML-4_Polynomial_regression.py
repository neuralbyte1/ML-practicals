Experiment 4:- Polynomial regression
Dataset:- Salary vs Experience Dataset

CODE:- 

import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression 
from sklearn.preprocessing import PolynomialFeatures 
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = pd.read_csv("Salary_Data.csv")

print(data.head()) 
print(data.info()) 
print(data.isnull().sum())

X = data[['YearsExperience']] 
y = data['Salary']

X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42 )

linear_model = LinearRegression()

linear_model.fit(X_train, y_train)

linear_pred = linear_model.predict(X_test)

poly = PolynomialFeatures(degree=2) 
X_train_poly = poly.fit_transform(X_train) 
X_test_poly = poly.transform(X_test)

poly_model = LinearRegression()

poly_model.fit(X_train_poly, y_train)

poly_pred = poly_model.predict(X_test_poly)

print("Linear Regression") 
print("MAE :", mean_absolute_error(y_test, linear_pred)) 
print("MSE :", mean_squared_error(y_test, linear_pred)) 
print("R2 Score :", r2_score(y_test, linear_pred)) 
print("Polynomial Regression") 
print("MAE :", mean_absolute_error(y_test, poly_pred)) 
print("MSE :", mean_squared_error(y_test, poly_pred)) 
print("R2 Score :", r2_score(y_test, poly_pred))

comparison = pd.DataFrame ({ 'Actual Salary': y_test.values, 'Linear Prediction': linear_pred, 'Polynomial Prediction': poly_pred }) print(comparison)

plt.figure(figsize=(8,5)) 
plt.scatter(X, y, label='Actual Data') 
plt.plot( X, linear_model.predict(X), label='Linear Regression' ) 
plt.xlabel("Years of Experience") 
plt.ylabel("Salary") 
plt.title("Linear Regression: Experience vs Salary")
plt.legend() plt.show()

import numpy as np 
X_curve = np.linspace( X.min().item(), X.max().item(), 100 ).reshape(-1, 1) 
X_curve_poly = poly.transform(X_curve) 
y_curve = poly_model.predict(X_curve_poly)

plt.figure(figsize=(9,6)) 
plt.scatter(X, y, label='Actual Data') 
plt.plot( X_curve, linear_model.predict(X_curve), linewidth=2, label='Linear Regression' ) 
plt.plot( X_curve, y_curve, linewidth=2, label='Polynomial Regression' ) 
plt.xlabel("Years of Experience") 
plt.ylabel("Salary") 
plt.title("Linear vs Polynomial Regression") 
plt.legend() 
plt.show()

new_experience = [[8]] 
linear_salary = linear_model.predict(new_experience) 
print("Linear Regression Prediction:", linear_salary[0])
