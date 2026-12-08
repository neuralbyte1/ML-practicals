Experiment 8:- MSE, MAE, RMSE, R², Adjusted R²
Dataset: Any regression dataset from previous experiments
CODE:-
import pandas as pd 
import numpy as np 
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression 
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv("student_marks.csv") 
print(df.head())

X = df[["time_study"]] 
y = df["Marks"]

X_train, X_test, y_train, y_test = train_test_split (X, y, test_size=0.2, random_state=42)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

n = len(y_test) = X_test.shape[1] adjusted_r2 = 1 - ((1 - r2) * (n - 1) / (n - p - 1))

print("Regression Model Evaluation:") 
print("MSE:", mse) 
print("MAE:", mae) 
print("RMSE:", rmse) 
print("R²:", r2) 
print("Adjusted R²:", adjusted_r2)
