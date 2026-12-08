Experiment 1:- Correlation
Dataset:- Student Performance Dataset
CODE:-
import pandas as pd import matplotlib.pyplot as plt from sklearn.model_selection import train_test_split from sklearn.linear_model import LinearRegression from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = pd.read_csv("student_performance.csv")

print(data.head())

print("Correlation Matrix") 
print(data.corr())

X = data[['Study Hours']] 
y = data['Exam Score']

X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42 )

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, y_pred)) 
print("MSE:", mean_squared_error(y_test, y_pred))
 print("R2 Score:", r2_score(y_test, y_pred))

plt.scatter(X_test['weekly_self_study_hours'], y_test, color='blue', label='Actual') plt.plot(X_test['weekly_self_study_hours'], y_pred, color='red', linewidth=2, label='Regression Line') plt.xlabel("Study Hours") 
plt.ylabel("Exam Score") plt.title("Study Hours vs Exam Score") 
plt.legend() 
plt.show()

