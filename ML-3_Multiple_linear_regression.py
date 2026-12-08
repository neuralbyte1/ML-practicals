Experiment 3:- Multiple linear regression
Dataset:- Housing Price Dataset

CODE:-
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression 
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = pd.read_csv("Housing.csv")

print(data.head()) 
print(data.info()) 
print(data.isnull().sum())

X = data[['area', 'bedrooms', 'bathrooms']] 
y = data['price']

X_train, X_test, y_train, y_test = train_test_split (X,y, test_size=0.2, random_state=42)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

result = pd.DataFrame ({ 'Actual Price': y_test, 'Predicted Price': y_pred }) 
print(result)

print("MAE :", mean_absolute_error(y_test, y_pred)) 
print("MSE:", mean_squared_error(y_test, y_pred)) 
print("R2 Score :", r2_score(y_test, y_pred))

print("Intercept :", model.intercept_) 
coefficients = pd.DataFrame({ 'Feature': X.columns, 'Coefficient': model.coef_ }) print("Regression Coefficients") 
print(coefficients)

new_house = [[2500, 3, 3]] 
predicted_price = model.predict(new_house) 
print ("Predicted House Price:", predicted_price[0])

plt.figure(figsize=(8,6)) 
plt.scatter(y_test, y_pred, color='blue') 
plt.xlabel("Actual Price") 
plt.ylabel("Predicted Price") 
plt.title("Actual Price vs Predicted Price") 
plt.show()

print("Regression Equation") 
print( "Price =", model.intercept_, "+", model.coef_[0], "* Area +", model.coef_[1], "* Bedrooms +", model.coef_[2], "* Bathrooms" )
