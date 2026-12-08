Experiment 2:- Simple linear regression
Datatset:- Student Marks Dataset

import pandas as pd
 import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression 
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = pd.read_csv("Student_Marks.csv")

print(data.head())
print(data.info())
print(data.isnull().sum())

X = data[['time_study']] 
y = data['Marks']

X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42 )

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("MAE :", mean_absolute_error(y_test, y_pred))
print("MSE :", mean_squared_error(y_test, y_pred)) print("R2 Score :", r2_score(y_test, y_pred))

plt.figure(figsize=(8,5)) 
plt.scatter(X_test, y_test, color='blue', label='Actual Marks') 
X_plot = X_test.sort_values(by='time_study') 
y_plot = model.predict(X_plot) 
plt.plot(X_plot, y_plot, color='red', linewidth=2, label='Regression Line') plt.xlabel("Hours Studied")
plt.ylabel("Marks") 
plt.title("Simple Linear Regression") 
plt.legend() 
plt.show()


